"""DynaSplashEngine: vLLM / SGLang-Style High-Throughput TPU LLM Inference Engine.

Loads standard HuggingFace decoder-only GQA LLMs (Qwen2/Qwen2.5, Llama-3, Mistral) directly
into JAX BF16 arrays on Cloud TPU (or CPU/GPU fallback) and accelerates BOTH:
1. Long-Context Prefill via DynaSplash V3 / Dense V2 (1.28x dense, up to 13.5x sparse at 64K)
2. Autoregressive Decode via Paged Dual-Smoothed INT8 KV Cache + GQA-Packed Sparse Decode
   (up to 8.0x decode attention speedup + 2.0x KV cache memory compression!)

Example:
    from dynasplash.serve import DynaSplashEngine, SamplingParams
    engine = DynaSplashEngine.from_pretrained(
        "Qwen/Qwen2.5-1.5B-Instruct", sparse_k=16, kv_quant="int8", max_seq_len=32768
    )
    res = engine.generate("Explain Cloud TPU MXUs concisely:", SamplingParams(max_tokens=128))
    print(res.text, res.metrics)
"""
from __future__ import annotations

import functools
import gc
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import jax
import jax.numpy as jnp

from dynasplash.api import attention as dynasplash_attention
from dynasplash.serve.kv_cache import (
    PagedDualSmoothKVCache,
    decode_layer_step,
    populate_layer_kv,
)


@dataclass
class ModelConfig:
    model_id: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    eos_token_id: int = 151645
    has_qkv_bias: bool = True


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0  # 0.0 -> deterministic greedy
    top_p: float = 1.0
    stop_token_ids: tuple[int, ...] = ()


@dataclass
class GenerationMetrics:
    prompt_tokens: int
    generated_tokens: int
    batch_size: int
    ttft_ms: float
    decode_total_ms: float
    tpot_ms: float
    decode_tok_per_sec: float
    kv_cache_mb: float
    kv_compression_ratio: float
    mode: str
    kv_quant: str


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    metrics: GenerationMetrics


def _build_rope_tables(max_seq_len: int, head_dim: int, rope_theta: float, rope_scaling: dict | None = None):
    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    if isinstance(rope_scaling, dict):
        rtype = rope_scaling.get("rope_type") or rope_scaling.get("type")
        if rtype == "llama3":
            factor = float(rope_scaling.get("factor", 8.0))
            low_f = float(rope_scaling.get("low_freq_factor", 1.0))
            high_f = float(rope_scaling.get("high_freq_factor", 4.0))
            old_ctx = float(rope_scaling.get("original_max_position_embeddings", 8192))
            low_wl = old_ctx / low_f
            high_wl = old_ctx / high_f
            wl = 2.0 * np.pi / inv_freq
            inv_llama = jnp.where(wl > low_wl, inv_freq / factor, inv_freq)
            smooth = (old_ctx / wl - low_f) / (high_f - low_f)
            smoothed = (1.0 - smooth) * inv_freq / factor + smooth * inv_freq
            is_med = (~(wl < high_wl)) & (~(wl > low_wl))
            inv_freq = jnp.where(is_med, smoothed, inv_llama)
    pos = jnp.arange(max_seq_len, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb).astype(jnp.bfloat16), jnp.sin(emb).astype(jnp.bfloat16)


def _apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array, head_dim: int) -> jax.Array:
    # x: [B, H, S, D]; cos, sin: [1, 1, S, D]
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    rot = jnp.concatenate([-x2, x1], axis=-1)
    return (x * cos + rot * sin).astype(jnp.bfloat16)


def _rms_norm(x: jax.Array, w: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    return (xf * jax.lax.rsqrt(var + eps)).astype(jnp.bfloat16) * w


def _sample_next_token(logits: jax.Array, params: SamplingParams, rng_key: jax.Array) -> jax.Array:
    """Sample [B] int32 next tokens from [B, V] float32 logits."""
    if params.temperature <= 1e-5:
        return jnp.argmax(logits, axis=-1).astype(jnp.int32)
    scaled = logits / params.temperature
    if params.top_p < 0.999:
        sorted_idx = jnp.argsort(-scaled, axis=-1)
        sorted_logits = jnp.take_along_axis(scaled, sorted_idx, axis=-1)
        probs = jax.nn.softmax(sorted_logits, axis=-1)
        cum = jnp.cumsum(probs, axis=-1)
        keep = cum - probs <= params.top_p
        sorted_logits = jnp.where(keep, sorted_logits, -1e30)
        # Scatter back or sample in sorted space
        chosen_pos = jax.random.categorical(rng_key, sorted_logits, axis=-1)
        return jnp.take_along_axis(sorted_idx, chosen_pos[:, None], axis=-1)[:, 0].astype(jnp.int32)
    return jax.random.categorical(rng_key, scaled, axis=-1).astype(jnp.int32)


class DynaSplashEngine:
    """Unified Prefill + Autoregressive Decode Serving Engine powered by DynaSplash."""

    def __init__(
        self,
        config: ModelConfig,
        embed_w: jax.Array,
        layers: list[dict[str, jax.Array]],
        final_norm_w: jax.Array,
        lm_head_w: jax.Array,
        tokenizer=None,
        *,
        mode: str = "sparse",          # "sparse", "dense", or "auto"
        precision: str = "asym_int8",  # "asym_int8", "bf16", or "auto"
        kv_quant: str = "int8",        # "int8" (2x compression) or "bf16"
        sparse_k: int = 16,
        alpha_env: float = 1.0,
        max_seq_len: int = 8192,
        bk: int = 128,
        dense_decode_fallback: bool = False,
    ):
        assert max_seq_len % bk == 0
        self.config = config
        self.embed_w = embed_w
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.tokenizer = tokenizer
        self.mode = mode
        self.precision = precision
        self.kv_quant = kv_quant
        self.sparse_k = sparse_k
        self.alpha_env = alpha_env
        self.max_seq_len = max_seq_len
        self.bk = bk
        self.dense_decode_fallback = dense_decode_fallback

        self.cos_table, self.sin_table = _build_rope_tables(
            max_seq_len, config.head_dim, config.rope_theta, config.rope_scaling
        )
        self._prefill_cache: dict[tuple[int, int], callable] = {}
        self._decode_step_fn = self._build_decode_step_fn()

        # Rolling server telemetry
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_generated_tokens = 0
        self.last_metrics: GenerationMetrics | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        mode: str = "sparse",
        precision: str = "asym_int8",
        kv_quant: str = "int8",
        sparse_k: int = 16,
        alpha_env: float = 1.0,
        max_seq_len: int = 8192,
        bk: int = 128,
        dense_decode_fallback: bool = False,
    ) -> "DynaSplashEngine":
        """Load any HuggingFace Qwen2/Qwen2.5/Llama/Mistral GQA model onto JAX/TPU.

        Streams directly from HuggingFace `.safetensors` shards into JAX BF16 arrays without
        instantiating a PyTorch model (avoids torch_xla/JAX TPU contention and 3x host RAM spikes).
        """
        import contextlib
        import glob
        import os
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        cfg = AutoConfig.from_pretrained(model_id)

        local_dir = model_id if os.path.isdir(model_id) else snapshot_download(
            model_id, allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json"]
        )
        shard_files = sorted(glob.glob(os.path.join(local_dir, "*.safetensors")))

        with contextlib.ExitStack() as stack:
            if shard_files:
                from safetensors import safe_open

                key_to_file: dict[str, str] = {}
                handles = {}
                for sf in shard_files:
                    h = stack.enter_context(safe_open(sf, framework="flax"))
                    handles[sf] = h
                    for k in h.keys():
                        key_to_file[k] = sf

                def load_tensor(name: str, transpose: bool = False) -> jax.Array:
                    arr = handles[key_to_file[name]].get_tensor(name).astype(jnp.bfloat16)
                    return arr.T if transpose else arr

                has_key = lambda name: name in key_to_file
            else:
                from transformers import AutoModelForCausalLM

                hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype="bfloat16")
                sd = hf_model.state_dict()

                def load_tensor(name: str, transpose: bool = False) -> jax.Array:
                    t = sd.pop(name)
                    arr = jnp.asarray(t.detach().float().numpy(), dtype=jnp.bfloat16)
                    return arr.T if transpose else arr

                has_key = lambda name: name in sd

            embed_w = load_tensor("model.embed_tokens.weight")
            final_norm_w = load_tensor("model.norm.weight")
            lm_head_w = (
                embed_w
                if (getattr(cfg, "tie_word_embeddings", True) or not has_key("lm_head.weight"))
                else load_tensor("lm_head.weight")
            )
            has_qkv_bias = has_key("model.layers.0.self_attn.q_proj.bias")

            layers = []
            for i in range(cfg.num_hidden_layers):
                p = f"model.layers.{i}"
                lw = {
                    "ln1": load_tensor(f"{p}.input_layernorm.weight"),
                    "wq": load_tensor(f"{p}.self_attn.q_proj.weight", transpose=True),
                    "wk": load_tensor(f"{p}.self_attn.k_proj.weight", transpose=True),
                    "wv": load_tensor(f"{p}.self_attn.v_proj.weight", transpose=True),
                    "wo": load_tensor(f"{p}.self_attn.o_proj.weight", transpose=True),
                    "ln2": load_tensor(f"{p}.post_attention_layernorm.weight"),
                    "wgate": load_tensor(f"{p}.mlp.gate_proj.weight", transpose=True),
                    "wup": load_tensor(f"{p}.mlp.up_proj.weight", transpose=True),
                    "wdown": load_tensor(f"{p}.mlp.down_proj.weight", transpose=True),
                }
                if has_qkv_bias:
                    lw["bq"] = load_tensor(f"{p}.self_attn.q_proj.bias")
                    lw["bk"] = load_tensor(f"{p}.self_attn.k_proj.bias")
                    lw["bv"] = load_tensor(f"{p}.self_attn.v_proj.bias")
                layers.append(lw)

        gc.collect()

        eos_id = getattr(cfg, "eos_token_id", 151645)
        if isinstance(eos_id, (list, tuple)):
            eos_id = int(eos_id[0])

        rope_scaling = getattr(cfg, "rope_scaling", None) or getattr(cfg, "rope_parameters", None)
        rope_theta = getattr(cfg, "rope_theta", None)
        if rope_theta is None and isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", 1000000.0)
        rope_theta = float(rope_theta if rope_theta is not None else 1000000.0)

        model_cfg = ModelConfig(
            model_id=model_id,
            vocab_size=int(cfg.vocab_size),
            hidden_size=int(cfg.hidden_size),
            intermediate_size=int(cfg.intermediate_size),
            num_hidden_layers=int(cfg.num_hidden_layers),
            num_attention_heads=int(cfg.num_attention_heads),
            num_key_value_heads=int(cfg.num_key_value_heads),
            head_dim=int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)),
            rms_norm_eps=float(cfg.rms_norm_eps),
            rope_theta=rope_theta,
            rope_scaling=dict(rope_scaling) if isinstance(rope_scaling, dict) else None,
            eos_token_id=int(eos_id),
            has_qkv_bias=has_qkv_bias,
        )

        gc.collect()

        return cls(
            model_cfg, embed_w, layers, final_norm_w, lm_head_w, tokenizer=tokenizer,
            mode=mode, precision=precision, kv_quant=kv_quant, sparse_k=sparse_k,
            alpha_env=alpha_env, max_seq_len=max_seq_len, bk=bk,
            dense_decode_fallback=dense_decode_fallback,
        )

    @classmethod
    def from_dummy_config(
        cls,
        *,
        num_layers: int = 2,
        hidden_size: int = 512,
        intermediate_size: int = 1024,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 2048,
        max_seq_len: int = 1024,
        mode: str = "sparse",
        precision: str = "asym_int8",
        kv_quant: str = "int8",
        sparse_k: int = 4,
        dense_decode_fallback: bool = False,
        seed: int = 0,
    ) -> "DynaSplashEngine":
        """Create a lightweight synthetic engine for unit testing & throughput benchmarking."""
        key = jax.random.PRNGKey(seed)
        D = hidden_size // num_attention_heads
        kv_dim = num_key_value_heads * D

        def randn(k, shape, std=0.02):
            return (jax.random.normal(k, shape, dtype=jnp.bfloat16) * jnp.bfloat16(std))

        ks = jax.random.split(key, 2 + num_layers * 8)
        embed_w = randn(ks[0], (vocab_size, hidden_size))
        final_norm_w = jnp.ones((hidden_size,), dtype=jnp.bfloat16)
        lm_head_w = embed_w

        layers = []
        for i in range(num_layers):
            o = 2 + i * 8
            layers.append({
                "ln1": jnp.ones((hidden_size,), dtype=jnp.bfloat16),
                "wq": randn(ks[o + 0], (hidden_size, hidden_size)),
                "wk": randn(ks[o + 1], (hidden_size, kv_dim)),
                "wv": randn(ks[o + 2], (hidden_size, kv_dim)),
                "wo": randn(ks[o + 3], (hidden_size, hidden_size)),
                "ln2": jnp.ones((hidden_size,), dtype=jnp.bfloat16),
                "wgate": randn(ks[o + 4], (hidden_size, intermediate_size)),
                "wup": randn(ks[o + 5], (hidden_size, intermediate_size)),
                "wdown": randn(ks[o + 6], (intermediate_size, hidden_size)),
            })

        cfg = ModelConfig(
            model_id="dynasplash-dummy",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=D,
            eos_token_id=0,
            has_qkv_bias=False,
        )
        return cls(
            cfg, embed_w, layers, final_norm_w, lm_head_w, tokenizer=None,
            mode=mode, precision=precision, kv_quant=kv_quant, sparse_k=sparse_k,
            max_seq_len=max_seq_len, dense_decode_fallback=dense_decode_fallback,
        )

    def _get_prefill_fn(self, batch_size: int, prompt_len: int):
        key = (batch_size, prompt_len)
        if key in self._prefill_cache:
            return self._prefill_cache[key]

        cfg = self.config
        H_Q, H_KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        max_seq = self.max_seq_len
        bk = self.bk
        mode = self.mode
        precision = self.precision
        kv_quant = self.kv_quant
        sparse_k = self.sparse_k
        alpha_env = self.alpha_env

        @jax.jit
        def prefill_fn(input_ids, cos_p, sin_p, layers_pytree, embed_w, final_norm_w, lm_head_w):
            # input_ids: [B, S_p]
            x = embed_w[input_ids]
            B, S_p, _ = x.shape

            kp_list, vp_list, sk_list, sv_list, vm_list, km_list, klm_list, kt_list, vt_list = (
                [], [], [], [], [], [], [], [], []
            )
            for lw in layers_pytree:
                h = _rms_norm(x, lw["ln1"], cfg.rms_norm_eps)
                q = h @ lw["wq"]
                k = h @ lw["wk"]
                v = h @ lw["wv"]
                if cfg.has_qkv_bias:
                    q = q + lw["bq"]
                    k = k + lw["bk"]
                    v = v + lw["bv"]
                q = q.reshape(B, S_p, H_Q, D).transpose(0, 2, 1, 3)
                k = k.reshape(B, S_p, H_KV, D).transpose(0, 2, 1, 3)
                v = v.reshape(B, S_p, H_KV, D).transpose(0, 2, 1, 3)
                q = _apply_rope(q, cos_p, sin_p, D)
                k = _apply_rope(k, cos_p, sin_p, D)

                # Stage layer KV into paged dual-smoothed cache
                kp, vp, skb, sv_l, vm_l, km_l, klm, kt, vt = populate_layer_kv(
                    k, v, max_seq_len=max_seq, bk=bk, kv_quant=kv_quant,
                )
                kp_list.append(kp); vp_list.append(vp); sk_list.append(skb)
                sv_list.append(sv_l); vm_list.append(vm_l); km_list.append(km_l)
                klm_list.append(klm); kt_list.append(kt); vt_list.append(vt)

                attn_out = dynasplash_attention(
                    q, k, v,
                    causal=True, mode=mode, precision=precision,
                    k_sel=sparse_k, alpha_env=alpha_env, bk=bk, bq=bk,
                )
                attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, S_p, H_Q * D)
                x = x + (attn_out @ lw["wo"])

                h2 = _rms_norm(x, lw["ln2"], cfg.rms_norm_eps)
                x = x + ((jax.nn.silu(h2 @ lw["wgate"]) * (h2 @ lw["wup"])) @ lw["wdown"])

            x = _rms_norm(x, final_norm_w, cfg.rms_norm_eps)
            logits = jnp.einsum(
                "bh,vh->bv", x[:, -1, :].astype(jnp.float32), lm_head_w.astype(jnp.float32)
            )
            cache = PagedDualSmoothKVCache(
                k_pages=jnp.stack(kp_list, axis=0),
                v_pages=jnp.stack(vp_list, axis=0),
                sk_blk=jnp.stack(sk_list, axis=0),
                sv=jnp.stack(sv_list, axis=0),
                v_mean=jnp.stack(vm_list, axis=0),
                k_mean=jnp.stack(km_list, axis=0),
                k_landmarks=jnp.stack(klm_list, axis=0),
                k_tail=jnp.stack(kt_list, axis=0),
                v_tail=jnp.stack(vt_list, axis=0),
                pos=jnp.int32(S_p),
                batch_size=B,
                num_kv_heads=H_KV,
                bk=bk,
                kv_quant=kv_quant,
            )
            return logits, cache

        self._prefill_cache[key] = prefill_fn
        return prefill_fn

    def _build_decode_step_fn(self):
        cfg = self.config
        H_Q, H_KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        bk = self.bk
        sparse_k = self.sparse_k
        kv_quant = self.kv_quant
        dense_fb = self.dense_decode_fallback
        coalesce = 4 if sparse_k >= 4 else 1

        # Donate KV cache buffers (arg 1) so decode updates HBM in-place with ZERO extra allocation!
        @functools.partial(jax.jit, donate_argnums=(1,))
        def decode_step(token_ids, cache: PagedDualSmoothKVCache, cos_t, sin_t, layers_pytree, embed_w, final_norm_w, lm_head_w):
            # token_ids: [B, 1]
            x = embed_w[token_ids]  # [B, 1, H]
            B = token_ids.shape[0]
            pos = cache.pos
            cos_1 = cos_t[pos][None, None, None, :]
            sin_1 = sin_t[pos][None, None, None, :]

            new_kp, new_vp, new_sk, new_klm, new_kt, new_vt = [], [], [], [], [], []
            for idx, lw in enumerate(layers_pytree):
                h = _rms_norm(x, lw["ln1"], cfg.rms_norm_eps)
                q = h @ lw["wq"]
                k = h @ lw["wk"]
                v = h @ lw["wv"]
                if cfg.has_qkv_bias:
                    q = q + lw["bq"]
                    k = k + lw["bk"]
                    v = v + lw["bv"]
                q = q.reshape(B, 1, H_Q, D).transpose(0, 2, 1, 3)
                k = k.reshape(B, 1, H_KV, D).transpose(0, 2, 1, 3)
                v = v.reshape(B, 1, H_KV, D).transpose(0, 2, 1, 3)
                q = _apply_rope(q, cos_1, sin_1, D)
                k = _apply_rope(k, cos_1, sin_1, D)

                attn_out, upd = decode_layer_step(
                    q, k, v,
                    cache.k_pages[idx], cache.v_pages[idx], cache.sk_blk[idx],
                    cache.sv[idx], cache.v_mean[idx], cache.k_mean[idx],
                    cache.k_landmarks[idx], cache.k_tail[idx], cache.v_tail[idx],
                    pos,
                    bk=bk, k_sel=sparse_k, coalesce=coalesce,
                    kv_quant=kv_quant, dense_fallback=dense_fb,
                )
                kp_i, vp_i, sk_i, klm_i, kt_i, vt_i = upd
                new_kp.append(kp_i); new_vp.append(vp_i); new_sk.append(sk_i)
                new_klm.append(klm_i); new_kt.append(kt_i); new_vt.append(vt_i)

                attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, 1, H_Q * D)
                x = x + (attn_out @ lw["wo"])

                h2 = _rms_norm(x, lw["ln2"], cfg.rms_norm_eps)
                x = x + ((jax.nn.silu(h2 @ lw["wgate"]) * (h2 @ lw["wup"])) @ lw["wdown"])

            x = _rms_norm(x, final_norm_w, cfg.rms_norm_eps)
            logits = jnp.einsum(
                "bh,vh->bv", x[:, 0, :].astype(jnp.float32), lm_head_w.astype(jnp.float32)
            )
            new_cache = PagedDualSmoothKVCache(
                k_pages=jnp.stack(new_kp, axis=0),
                v_pages=jnp.stack(new_vp, axis=0),
                sk_blk=jnp.stack(new_sk, axis=0),
                sv=cache.sv,
                v_mean=cache.v_mean,
                k_mean=cache.k_mean,
                k_landmarks=jnp.stack(new_klm, axis=0),
                k_tail=jnp.stack(new_kt, axis=0),
                v_tail=jnp.stack(new_vt, axis=0),
                pos=pos + jnp.int32(1),
                batch_size=B,
                num_kv_heads=H_KV,
                bk=bk,
                kv_quant=kv_quant,
            )
            return logits, new_cache

        return decode_step

    def generate_ids_batch(
        self,
        prompt_ids: np.ndarray | jax.Array,  # [B, S_p] int32
        params: SamplingParams | None = None,
        *,
        ignore_eos: bool = False,
        seed: int = 42,
    ) -> tuple[list[list[int]], GenerationMetrics]:
        """Run end-to-end batched prefill + autoregressive decode on TPU/JAX."""
        if params is None:
            params = SamplingParams()
        ids = jnp.asarray(prompt_ids, dtype=jnp.int32)
        if ids.ndim == 1:
            ids = ids[None, :]
        B, S_p = ids.shape
        assert S_p + params.max_tokens <= self.max_seq_len, (
            f"S_p ({S_p}) + max_tokens ({params.max_tokens}) > max_seq_len ({self.max_seq_len})"
        )

        cos_p = self.cos_table[:S_p][None, None, :, :]
        sin_p = self.sin_table[:S_p][None, None, :, :]
        prefill_fn = self._get_prefill_fn(B, S_p)

        t0 = time.perf_counter()
        logits, cache = prefill_fn(
            ids, cos_p, sin_p, self.layers, self.embed_w, self.final_norm_w, self.lm_head_w
        )
        jax.block_until_ready(logits)
        ttft_ms = (time.perf_counter() - t0) * 1e3

        kv_mb = cache.memory_bytes / (1024.0 * 1024.0)
        kv_comp = cache.compression_ratio

        rng = jax.random.PRNGKey(seed)
        rng, sub = jax.random.split(rng)
        next_tok = _sample_next_token(logits, params, sub)  # [B]
        generated = [[int(t)] for t in np.asarray(next_tok)]

        stop_set = set(params.stop_token_ids)
        if not ignore_eos:
            stop_set.add(self.config.eos_token_id)

        t_dec0 = time.perf_counter()
        decode_steps = 0
        for _ in range(1, params.max_tokens):
            if (not ignore_eos) and all(g[-1] in stop_set for g in generated):
                break
            logits, cache = self._decode_step_fn(
                next_tok[:, None], cache, self.cos_table, self.sin_table,
                self.layers, self.embed_w, self.final_norm_w, self.lm_head_w,
            )
            rng, sub = jax.random.split(rng)
            next_tok = _sample_next_token(logits, params, sub)
            toks_host = np.asarray(next_tok)
            for b in range(B):
                generated[b].append(int(toks_host[b]))
            decode_steps += 1

        decode_total_ms = (time.perf_counter() - t_dec0) * 1e3
        tpot_ms = decode_total_ms / max(1, decode_steps)
        total_dec_toks = B * decode_steps
        decode_tok_s = (total_dec_toks / (decode_total_ms / 1e3)) if decode_total_ms > 0 else 0.0

        metrics = GenerationMetrics(
            prompt_tokens=int(S_p),
            generated_tokens=int(len(generated[0])),
            batch_size=int(B),
            ttft_ms=ttft_ms,
            decode_total_ms=decode_total_ms,
            tpot_ms=tpot_ms,
            decode_tok_per_sec=decode_tok_s,
            kv_cache_mb=kv_mb,
            kv_compression_ratio=kv_comp,
            mode=self.mode,
            kv_quant=self.kv_quant,
        )
        self.total_requests += B
        self.total_prompt_tokens += B * S_p
        self.total_generated_tokens += sum(len(g) for g in generated)
        self.last_metrics = metrics
        return generated, metrics

    def generate(
        self,
        prompt: str,
        params: SamplingParams | None = None,
    ) -> GenerationResult:
        """Generate text from a string prompt using the loaded HuggingFace tokenizer."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not attached (use generate_ids_batch for dummy models).")
        ids = self.tokenizer(prompt, return_tensors="np")["input_ids"]
        gen_batch, metrics = self.generate_ids_batch(ids, params)
        toks = gen_batch[0]
        if toks and toks[-1] == self.config.eos_token_id:
            toks = toks[:-1]
        text = self.tokenizer.decode(toks, skip_special_tokens=True)
        return GenerationResult(text=text, token_ids=toks, metrics=metrics)

    def stream_generate(
        self,
        prompt: str,
        params: SamplingParams | None = None,
    ) -> Iterator[str]:
        """Yield incremental decoded text chunks for OpenAI SSE streaming."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not attached.")
        if params is None:
            params = SamplingParams()
        ids = jnp.asarray(self.tokenizer(prompt, return_tensors="np")["input_ids"], dtype=jnp.int32)
        B, S_p = ids.shape
        cos_p = self.cos_table[:S_p][None, None, :, :]
        sin_p = self.sin_table[:S_p][None, None, :, :]
        logits, cache = self._get_prefill_fn(B, S_p)(
            ids, cos_p, sin_p, self.layers, self.embed_w, self.final_norm_w, self.lm_head_w
        )
        rng = jax.random.PRNGKey(42)
        rng, sub = jax.random.split(rng)
        next_tok = _sample_next_token(logits, params, sub)
        stop_set = set(params.stop_token_ids) | {self.config.eos_token_id}

        acc_ids: list[int] = []
        prev_text = ""
        for step in range(params.max_tokens):
            tid = int(np.asarray(next_tok)[0])
            if tid in stop_set:
                break
            acc_ids.append(tid)
            full_text = self.tokenizer.decode(acc_ids, skip_special_tokens=True)
            delta = full_text[len(prev_text):]
            prev_text = full_text
            if delta:
                yield delta
            if step + 1 >= params.max_tokens:
                break
            logits, cache = self._decode_step_fn(
                next_tok[:, None], cache, self.cos_table, self.sin_table,
                self.layers, self.embed_w, self.final_norm_w, self.lm_head_w,
            )
            rng, sub = jax.random.split(rng)
            next_tok = _sample_next_token(logits, params, sub)
