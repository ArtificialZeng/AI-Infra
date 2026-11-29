#!/usr/bin/env python3
"""Reliable Colab TPU runner with automatic retry on transient WebSocket drops."""
import subprocess
import sys
import time
import os

def run_script(script_path: str, session: str = "tpu-research", timeout: int = 240, max_retries: int = 4) -> int:
    # Prepend sys.modules eviction for dynasplash so persistent IPython kernel picks up synced edits!
    import tempfile
    with open(script_path, "r") as f:
        src = f.read()
    preamble = (
        "import sys as _sys\n"
        "for _m in list(_sys.modules):\n"
        "    if _m == 'dynasplash' or _m.startswith('dynasplash.'):\n"
        "        del _sys.modules[_m]\n"
        "if '/content' not in _sys.path:\n"
        "    _sys.path.insert(0, '/content')\n"
    )
    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    tmp.write(preamble + src)
    tmp.close()
    try:
        for attempt in range(1, max_retries + 1):
            cmd = ["colab", "exec", "-s", session, "-f", tmp.name, "--timeout", str(timeout)]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            lost_conn = False
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                if "RuntimeError: Connection was lost" in line:
                    lost_conn = True
                    time.sleep(0.3)
                    proc.kill()
                    break
            rc = proc.wait()
            if not lost_conn and rc == 0:
                return 0
            if lost_conn:
                print(f"[run_tpu] WebSocket dropped on attempt {attempt}/{max_retries}, retrying in 2s...", file=sys.stderr, flush=True)
                time.sleep(2)
                continue
            return rc
        print(f"[run_tpu] Failed after {max_retries} attempts.", file=sys.stderr, flush=True)
        return 1
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: run_tpu.py <script.py> [session] [timeout]", file=sys.stderr)
        sys.exit(2)
    script = sys.argv[1]
    sess = sys.argv[2] if len(sys.argv) > 2 else "tpu-research"
    tout = int(sys.argv[3]) if len(sys.argv) > 3 else 240
    sys.exit(run_script(script, sess, tout))
