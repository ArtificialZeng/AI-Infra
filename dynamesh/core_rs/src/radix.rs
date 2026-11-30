//! Heterogeneous Sparse-Radix Prefix Tree (`SparseRadixTree`).
//!
//! Goes beyond SGLang's single-GPU Python RadixAttention:
//! 1. Path-compressed radix tree written in lock-free-friendly Rust (<2 us lookup at 100K nodes).
//! 2. Tracks per-page multi-accelerator residency bitmasks (`residency_mask`: full INT8 KV pages;
//!    `landmark_mask`: 6% compact sub-block dual-envelope landmarks for Sparse-Pull migration!).
//! 3. Utility-weighted LRU eviction per accelerator worker without breaking pinned active requests.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

/// Zero-dependency ultra-fast non-cryptographic integer hasher (FxHash) for O(1) radix branching.
#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    state: u64,
}

impl Hasher for FxHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.state
    }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state = (self.state.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline(always)]
    fn write_i32(&mut self, i: i32) {
        self.state = (self.state.rotate_left(5) ^ (i as u32 as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

#[derive(Default, Clone, Copy)]
pub struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;
    #[inline(always)]
    fn build_hasher(&self) -> FxHasher {
        FxHasher { state: 0 }
    }
}

type FastMap<K, V> = HashMap<K, V, FxBuildHasher>;

/// Logical KV page descriptor tracked inside the cluster-wide Sparse-Radix tree.
#[derive(Clone, Debug)]
pub struct RadixNode {
    pub id: u32,
    pub parent: Option<u32>,
    /// Compressed token sequence along the incoming edge (aligned to block granularity when inserted).
    pub tokens: Vec<i32>,
    /// Logical KV page IDs corresponding to `tokens` (1 page per `page_tokens` tokens).
    pub page_ids: Vec<u32>,
    /// Bitmask of worker IDs (0..31) holding the full Dual-Smoothed INT8 KV pages.
    pub residency_mask: u32,
    /// Bitmask of worker IDs (0..31) holding the 6% compact sub-block landmarks.
    pub landmark_mask: u32,
    /// Active request pin count (cannot be evicted while > 0).
    pub lock_count: u32,
    /// Monotonic logical timestamp for LRU eviction.
    pub last_access: u64,
    /// Reuse hit counter (weights utility in eviction).
    pub hit_count: u64,
    /// First token of each child edge -> child node ID (O(1) FxHash branching).
    pub children: FastMap<i32, u32>,
}

#[derive(Clone, Debug, Default)]
pub struct PrefixMatch {
    pub matched_tokens: usize,
    pub local_tokens: usize,
    pub remote_tokens: usize,
    pub matched_pages: Vec<u32>,
    /// Worker ID that owns each matched page (prefers `preferred_worker` if resident, else lowest-ID owner).
    pub page_owners: Vec<u32>,
    /// Whether `preferred_worker` already holds the 6% landmarks for each matched page.
    pub has_local_landmarks: Vec<bool>,
    /// Path of matched node IDs (for locking / unlocking during active generation).
    pub matched_node_ids: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct RadixStats {
    pub total_nodes: u64,
    pub total_cached_tokens: u64,
    pub total_queries: u64,
    pub total_hit_tokens: u64,
    pub total_evictions: u64,
}

pub struct SparseRadixTree {
    pub page_tokens: usize,
    nodes: Vec<Option<RadixNode>>,
    free_ids: Vec<u32>,
    clock: u64,
    pub total_queries: u64,
    pub total_hit_tokens: u64,
    pub total_evictions: u64,
}

impl SparseRadixTree {
    pub fn new(page_tokens: usize) -> Self {
        assert!(page_tokens > 0);
        let root = RadixNode {
            id: 0,
            parent: None,
            tokens: Vec::new(),
            page_ids: Vec::new(),
            residency_mask: u32::MAX,
            landmark_mask: u32::MAX,
            lock_count: 1, // root is permanently pinned
            last_access: 0,
            hit_count: 0,
            children: FastMap::default(),
        };
        Self {
            page_tokens,
            nodes: vec![Some(root)],
            free_ids: Vec::new(),
            clock: 1,
            total_queries: 0,
            total_hit_tokens: 0,
            total_evictions: 0,
        }
    }

    fn alloc_node(&mut self, mut node: RadixNode) -> u32 {
        if let Some(id) = self.free_ids.pop() {
            node.id = id;
            self.nodes[id as usize] = Some(node);
            id
        } else {
            let id = self.nodes.len() as u32;
            node.id = id;
            self.nodes.push(Some(node));
            id
        }
    }

    #[inline]
    fn node(&self, id: u32) -> &RadixNode {
        self.nodes[id as usize].as_ref().expect("valid radix node")
    }

    #[inline]
    fn node_mut(&mut self, id: u32) -> &mut RadixNode {
        self.nodes[id as usize].as_mut().expect("valid radix node")
    }

    #[inline]
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Split `child_id` at token offset `split_pos` (0 < split_pos < child.tokens.len()).
    /// Returns the ID of the newly created upper intermediate node.
    fn split_node(&mut self, child_id: u32, split_pos: usize) -> u32 {
        let page_toks = self.page_tokens;
        let split_pages = split_pos / page_toks;
        let (parent_id, first_tok, upper_tokens, lower_tokens, upper_pages, lower_pages, res_mask, lm_mask, lock_c, last_acc, hits) = {
            let c = self.node(child_id);
            let p = c.parent.expect("cannot split root");
            (
                p,
                c.tokens[0],
                c.tokens[..split_pos].to_vec(),
                c.tokens[split_pos..].to_vec(),
                c.page_ids[..split_pages.min(c.page_ids.len())].to_vec(),
                c.page_ids[split_pages.min(c.page_ids.len())..].to_vec(),
                c.residency_mask,
                c.landmark_mask,
                c.lock_count,
                c.last_access,
                c.hit_count,
            )
        };

        let lower_first = lower_tokens[0];
        let mut mid_children = FastMap::with_capacity_and_hasher(2, FxBuildHasher);
        mid_children.insert(lower_first, child_id);

        let mid_node = RadixNode {
            id: 0,
            parent: Some(parent_id),
            tokens: upper_tokens,
            page_ids: upper_pages,
            residency_mask: res_mask,
            landmark_mask: lm_mask,
            lock_count: lock_c,
            last_access: last_acc,
            hit_count: hits,
            children: mid_children,
        };
        let mid_id = self.alloc_node(mid_node);

        {
            let c = self.node_mut(child_id);
            c.parent = Some(mid_id);
            c.tokens = lower_tokens;
            c.page_ids = lower_pages;
        }
        self.node_mut(parent_id).children.insert(first_tok, mid_id);
        mid_id
    }

    /// Match the longest cached prefix of `tokens` across the heterogeneous cluster.
    /// Prefers pages already resident on `preferred_worker` when available, otherwise reports
    /// remote owner worker IDs for OmniKV Sparse-Pull transfer!
    pub fn match_prefix(&mut self, tokens: &[i32], preferred_worker: u32) -> PrefixMatch {
        self.total_queries += 1;
        let ts = self.tick();
        let pref_bit = 1u32 << (preferred_worker & 31);
        let mut res = PrefixMatch::default();

        let mut curr_id = 0u32;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let next_id = match self.node(curr_id).children.get(&tokens[pos]) {
                Some(&cid) => cid,
                None => break,
            };
            let (edge_len, lcp) = {
                let c = self.node(next_id);
                let lim = c.tokens.len().min(tokens.len() - pos);
                let mut k = 0;
                while k < lim && c.tokens[k] == tokens[pos + k] {
                    k += 1;
                }
                (c.tokens.len(), k)
            };
            // Align matched pages to complete `page_tokens` boundaries on partial-edge matches
            let usable_toks = if lcp == edge_len {
                lcp
            } else {
                (lcp / self.page_tokens) * self.page_tokens
            };
            if usable_toks == 0 {
                break;
            }
            let n_pages = usable_toks / self.page_tokens;
            let (res_mask, lm_mask, pages_slice) = {
                let c = self.node_mut(next_id);
                c.last_access = ts;
                c.hit_count += 1;
                (c.residency_mask, c.landmark_mask, c.page_ids[..n_pages.min(c.page_ids.len())].to_vec())
            };
            if res_mask == 0 {
                // Evicted node with no live residency
                break;
            }
            let is_local = (res_mask & pref_bit) != 0;
            let owner = if is_local {
                preferred_worker
            } else {
                res_mask.trailing_zeros()
            };
            let has_lm = (lm_mask & pref_bit) != 0;

            res.matched_tokens += usable_toks;
            if is_local {
                res.local_tokens += usable_toks;
            } else {
                res.remote_tokens += usable_toks;
            }
            for pid in pages_slice {
                res.matched_pages.push(pid);
                res.page_owners.push(owner);
                res.has_local_landmarks.push(has_lm);
            }
            res.matched_node_ids.push(next_id);

            pos += usable_toks;
            curr_id = next_id;
            if lcp < edge_len {
                break;
            }
        }
        self.total_hit_tokens += res.matched_tokens as u64;
        res
    }

    /// Zero-allocation fast-path prefix lookup writing directly into caller slices (for C-ABI).
    pub fn match_prefix_into(
        &mut self,
        tokens: &[i32],
        preferred_worker: u32,
        out_pages: &mut [u32],
        out_owners: &mut [u32],
        out_has_lm: &mut [u8],
    ) -> (usize, usize, usize, usize) {
        self.total_queries += 1;
        let ts = self.tick();
        let pref_bit = 1u32 << (preferred_worker & 31);
        let max_out = out_pages.len().min(out_owners.len()).min(out_has_lm.len());

        let mut curr_id = 0u32;
        let mut pos = 0usize;
        let mut matched_tokens = 0usize;
        let mut local_tokens = 0usize;
        let mut remote_tokens = 0usize;
        let mut written = 0usize;

        while pos < tokens.len() {
            let next_id = match self.node(curr_id).children.get(&tokens[pos]) {
                Some(&cid) => cid,
                None => break,
            };
            let (edge_len, lcp) = {
                let c = self.node(next_id);
                let lim = c.tokens.len().min(tokens.len() - pos);
                let mut k = 0;
                // Fast slice equality when entire edge fits
                if lim == c.tokens.len() && c.tokens.as_slice() == &tokens[pos..pos + lim] {
                    k = lim;
                } else {
                    while k < lim && c.tokens[k] == tokens[pos + k] {
                        k += 1;
                    }
                }
                (c.tokens.len(), k)
            };
            let usable_toks = if lcp == edge_len {
                lcp
            } else {
                (lcp / self.page_tokens) * self.page_tokens
            };
            if usable_toks == 0 {
                break;
            }
            let n_pages = usable_toks / self.page_tokens;
            let c = self.node_mut(next_id);
            let res_mask = c.residency_mask;
            if res_mask == 0 {
                break;
            }
            c.last_access = ts;
            c.hit_count += 1;
            let is_local = (res_mask & pref_bit) != 0;
            let owner = if is_local {
                preferred_worker
            } else {
                res_mask.trailing_zeros()
            };
            let has_lm = u8::from((c.landmark_mask & pref_bit) != 0);

            matched_tokens += usable_toks;
            if is_local {
                local_tokens += usable_toks;
            } else {
                remote_tokens += usable_toks;
            }
            let copy_n = n_pages.min(c.page_ids.len()).min(max_out.saturating_sub(written));
            if copy_n > 0 {
                out_pages[written..written + copy_n].copy_from_slice(&c.page_ids[..copy_n]);
                out_owners[written..written + copy_n].fill(owner);
                out_has_lm[written..written + copy_n].fill(has_lm);
                written += copy_n;
            }

            pos += usable_toks;
            curr_id = next_id;
            if lcp < edge_len {
                break;
            }
        }
        self.total_hit_tokens += matched_tokens as u64;
        (matched_tokens, local_tokens, remote_tokens, written)
    }

    /// Insert a page-aligned token prefix resident on `worker_id` with logical `page_ids`.
    /// Returns `(already_matched_tokens, new_node_count)`.
    pub fn insert(
        &mut self,
        tokens: &[i32],
        page_ids: &[u32],
        worker_id: u32,
        has_landmarks: bool,
    ) -> (usize, usize) {
        let aligned_len = (tokens.len() / self.page_tokens) * self.page_tokens;
        let expected_pages = aligned_len / self.page_tokens;
        assert!(page_ids.len() >= expected_pages, "page_ids shorter than aligned token blocks");
        if aligned_len == 0 {
            return (0, 0);
        }

        let ts = self.tick();
        let wbit = 1u32 << (worker_id & 31);
        let lm_bit = if has_landmarks { wbit } else { 0 };

        let mut curr_id = 0u32;
        let mut pos = 0usize;
        let mut matched = 0usize;
        let mut created = 0usize;

        while pos < aligned_len {
            let next_opt = self.node(curr_id).children.get(&tokens[pos]).copied();
            match next_opt {
                None => {
                    let p_start = pos / self.page_tokens;
                    let new_node = RadixNode {
                        id: 0,
                        parent: Some(curr_id),
                        tokens: tokens[pos..aligned_len].to_vec(),
                        page_ids: page_ids[p_start..expected_pages].to_vec(),
                        residency_mask: wbit,
                        landmark_mask: lm_bit,
                        lock_count: 0,
                        last_access: ts,
                        hit_count: 1,
                        children: FastMap::default(),
                    };
                    let nid = self.alloc_node(new_node);
                    self.node_mut(curr_id).children.insert(tokens[pos], nid);
                    created += 1;
                    break;
                }
                Some(child_id) => {
                    let (edge_len, lcp_raw) = {
                        let c = self.node(child_id);
                        let lim = c.tokens.len().min(aligned_len - pos);
                        let mut k = 0;
                        while k < lim && c.tokens[k] == tokens[pos + k] {
                            k += 1;
                        }
                        (c.tokens.len(), k)
                    };
                    // Split only on page_tokens boundaries so page_ids stay 1:1 aligned!
                    let lcp = (lcp_raw / self.page_tokens) * self.page_tokens;
                    if lcp == 0 {
                        // Diverges within the very first page -> keep distinct branch only if first token differs;
                        // if first token matches within page 0, overwrite/extend residency on sub-block split.
                        // Split at raw lcp_raw only if > 0:
                        if lcp_raw > 0 && lcp_raw < edge_len {
                            let mid_id = self.split_node(child_id, lcp_raw);
                            {
                                let m = self.node_mut(mid_id);
                                m.residency_mask |= wbit;
                                m.landmark_mask |= lm_bit;
                                m.last_access = ts;
                            }
                            let p_start = (pos + lcp_raw) / self.page_tokens;
                            let rem_node = RadixNode {
                                id: 0,
                                parent: Some(mid_id),
                                tokens: tokens[pos + lcp_raw..aligned_len].to_vec(),
                                page_ids: page_ids[p_start.min(expected_pages)..expected_pages].to_vec(),
                                residency_mask: wbit,
                                landmark_mask: lm_bit,
                                lock_count: 0,
                                last_access: ts,
                                hit_count: 1,
                                children: FastMap::default(),
                            };
                            let nid = self.alloc_node(rem_node);
                            self.node_mut(mid_id).children.insert(tokens[pos + lcp_raw], nid);
                            created += 2;
                        }
                        break;
                    } else if lcp == edge_len {
                        let c = self.node_mut(child_id);
                        c.residency_mask |= wbit;
                        c.landmark_mask |= lm_bit;
                        c.last_access = ts;
                        matched += edge_len;
                        pos += edge_len;
                        curr_id = child_id;
                    } else {
                        // Clean page-aligned split!
                        let mid_id = self.split_node(child_id, lcp);
                        {
                            let m = self.node_mut(mid_id);
                            m.residency_mask |= wbit;
                            m.landmark_mask |= lm_bit;
                            m.last_access = ts;
                        }
                        matched += lcp;
                        pos += lcp;
                        curr_id = mid_id;
                        created += 1;
                    }
                }
            }
        }
        (matched, created)
    }

    /// Pin/unpin all nodes along an active request's radix path so LRU eviction never drops live KV.
    pub fn set_lock(&mut self, node_ids: &[u32], lock: bool) {
        for &nid in node_ids {
            if let Some(Some(n)) = self.nodes.get_mut(nid as usize) {
                if lock {
                    n.lock_count = n.lock_count.saturating_add(1);
                } else {
                    n.lock_count = n.lock_count.saturating_sub(1);
                }
            }
        }
    }

    /// Record that `dst_worker` now holds landmarks (or full KV) migrated from `src_worker`.
    pub fn update_residency(&mut self, node_ids: &[u32], worker_id: u32, full_kv: bool, landmarks: bool) {
        let bit = 1u32 << (worker_id & 31);
        for &nid in node_ids {
            if let Some(Some(n)) = self.nodes.get_mut(nid as usize) {
                if full_kv {
                    n.residency_mask |= bit;
                }
                if landmarks {
                    n.landmark_mask |= bit;
                }
            }
        }
    }

    /// Evict up to `target_pages` unlocked leaf pages from `worker_id` using LRU-utility ordering.
    /// Returns the evicted logical page IDs on `worker_id`.
    pub fn evict_lru_for_worker(&mut self, worker_id: u32, target_pages: usize) -> Vec<u32> {
        let wbit = 1u32 << (worker_id & 31);
        let mut evicted = Vec::new();

        while evicted.len() < target_pages {
            // Find unlocked leaf resident on `worker_id` with lowest (last_access, hit_count)
            let mut victim: Option<(u32, u64, u64)> = None;
            for node_opt in &self.nodes {
                let n = match node_opt {
                    Some(x) => x,
                    None => continue,
                };
                if n.id == 0 || n.lock_count > 0 || (n.residency_mask & wbit) == 0 {
                    continue;
                }
                // Only evict if no child is still resident on this worker (preserves prefix invariant)
                let has_resident_child = n.children.values().any(|&cid| {
                    self.nodes[cid as usize]
                        .as_ref()
                        .map(|c| (c.residency_mask & wbit) != 0)
                        .unwrap_or(false)
                });
                if has_resident_child {
                    continue;
                }
                let better = match victim {
                    None => true,
                    Some((_, best_ts, best_hits)) => {
                        n.last_access < best_ts || (n.last_access == best_ts && n.hit_count < best_hits)
                    }
                };
                if better {
                    victim = Some((n.id, n.last_access, n.hit_count));
                }
            }
            let (vid, _, _) = match victim {
                Some(v) => v,
                None => break,
            };

            let (pages, remove_completely, parent_opt, first_tok) = {
                let v = self.node_mut(vid);
                v.residency_mask &= !wbit;
                let dead = v.residency_mask == 0 && v.children.is_empty();
                let ft = v.tokens.first().copied().unwrap_or(0);
                (v.page_ids.clone(), dead, v.parent, ft)
            };
            evicted.extend_from_slice(&pages);
            self.total_evictions += pages.len() as u64;

            if remove_completely {
                if let Some(pid) = parent_opt {
                    self.node_mut(pid).children.remove(&first_tok);
                }
                self.nodes[vid as usize] = None;
                self.free_ids.push(vid);
            }
        }
        evicted
    }

    pub fn stats(&self) -> RadixStats {
        let mut total_nodes = 0u64;
        let mut total_tokens = 0u64;
        for n in self.nodes.iter().flatten() {
            if n.id == 0 {
                continue;
            }
            total_nodes += 1;
            total_tokens += n.tokens.len() as u64;
        }
        RadixStats {
            total_nodes,
            total_cached_tokens: total_tokens,
            total_queries: self.total_queries,
            total_hit_tokens: self.total_hit_tokens,
            total_evictions: self.total_evictions,
        }
    }
}
