"""Soak test on a real GPU: run the full report graph for three kinds of place.

Start ComfyUI first (with this pack installed and models provisioned), then:

    python scripts/dmm_soak.py --comfy-root C:\\ComfyUI --tier 16gb --rounds 3

Places, chosen to cover each scene path:
  * Helsinki, FI   - live traffic cameras (Digitraffic)
  * Nairobi, KE    - no camera feed: satellite wide shot plus a drawn scene
  * 0, -140        - open Pacific: marine lane, synthetic shots only

For every run it records wall time, the per-stage timing and VRAM log the
nodes write, whole-card VRAM from nvidia-smi sampled every second, and checks
the finished report: the manifest passes the acceptance rules, and audio and
video lengths agree within 0.25 s.  Results go to a JSON file and a short
table on screen.  It talks only to ComfyUI on 127.0.0.1.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dmm_workflows import TIERS, api_prompt, load_pack  # noqa: E402

PLACES = (("camera", "Helsinki, FI"), ("no_camera", "Nairobi, KE"), ("at_sea", "0, -140"))
AV_TOLERANCE_S = 0.25


class VramSampler(threading.Thread):
    """Whole-card memory from nvidia-smi, so ONNX and CUDA context count too."""

    def __init__(self):
        super().__init__(daemon=True)
        self.exe = shutil.which("nvidia-smi")
        self.peak_mib = None
        self._halt = threading.Event()

    def run(self):
        if not self.exe:
            return
        while not self._halt.is_set():
            try:
                out = subprocess.run([self.exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5, check=False).stdout
                used = max(int(x) for x in out.split() if x.strip().isdigit())
                self.peak_mib = used if self.peak_mib is None else max(self.peak_mib, used)
            except Exception:  # noqa: BLE001,S110 - sampling is best effort
                pass
            self._halt.wait(1.0)

    def stop(self) -> None:
        self._halt.set()


def _call(port: int, path: str, body: dict | None = None) -> dict:
    url = "http://127.0.0.1:%d%s" % (port, path)
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})  # noqa: S310 - fixed localhost
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed localhost
        return json.loads(resp.read().decode("utf-8"))


def run_one(port: int, prompt: dict, timeout_s: int) -> dict:
    queued = _call(port, "/prompt", {"prompt": prompt, "client_id": "dmm-soak"})
    if queued.get("node_errors"):
        return {"ok": False, "error": "node errors: %s" % json.dumps(queued["node_errors"])[:400]}
    pid = queued["prompt_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        hist = _call(port, "/history/" + pid).get(pid)
        if hist:
            status = hist.get("status", {})
            if status.get("status_str") == "error" or not status.get("completed", True):
                msgs = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
                return {"ok": False, "error": json.dumps(msgs)[:600]}
            texts = (hist.get("outputs", {}).get("7", {}) or {}).get("text") or []
            return {"ok": bool(texts), "report": texts[0] if texts else ""}
        time.sleep(2.0)
    return {"ok": False, "error": "timed out after %d s" % timeout_s}


def _probe(path: Path, stream: str) -> float | None:
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    out = subprocess.run([exe, "-v", "error", "-select_streams", stream, "-show_entries",
                          "stream=duration", "-of", "default=nw=1:nk=1", str(path)],
                         capture_output=True, text=True, timeout=60, check=False).stdout.strip()
    try:
        return float(out.splitlines()[0])
    except (ValueError, IndexError):
        return None


def check_report(comfy_root: Path, rel: str) -> list:
    pack = load_pack()
    from importlib import import_module

    acceptance = import_module(pack.__name__ + ".dmm.acceptance")
    problems = []
    mp4 = comfy_root / "output" / rel
    manifest_path = mp4.with_suffix(".json")
    if not mp4.is_file():
        return ["report file missing"]
    if manifest_path.is_file():
        problems += acceptance.manifest_problems(json.loads(manifest_path.read_text(encoding="utf-8")))
    else:
        problems.append("manifest missing")
    v, a = _probe(mp4, "v:0"), _probe(mp4, "a:0")
    if v is not None and a is not None and abs(v - a) > AV_TOLERANCE_S:
        problems.append("audio %.2f s vs video %.2f s" % (a, v))
    return problems


def latest_stages(state_dir: Path, since: float) -> list:
    runs = [p for p in (state_dir / "runs").glob("*") if p.is_dir() and p.stat().st_mtime >= since]
    for run in sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True):
        f = run / "stages.json"
        if f.is_file():
            return json.loads(f.read_text(encoding="utf-8")).get("stages", [])
    return []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DMM soak test against a local ComfyUI")
    ap.add_argument("--comfy-root", type=Path, required=True, help="ComfyUI folder (holds output/ and user/)")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--tier", choices=TIERS, default="16gb")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per run")
    ap.add_argument("--out", type=Path, default=Path("dmm_soak_results.json"))
    args = ap.parse_args(argv)
    state_dir = args.comfy_root / "user" / "__data_media_machine"

    results = []
    for rnd in range(args.rounds):
        for kind, place in PLACES:
            sampler = VramSampler()
            sampler.start()
            started = time.time()
            try:
                res = run_one(args.port, api_prompt(args.tier, place, seed=rnd), args.timeout)
            except urllib.error.HTTPError as exc:     # ComfyUI refused the graph and says why
                res = {"ok": False, "error": "HTTP %d: %s" % (exc.code, exc.read(600).decode("utf-8", "replace"))}
            except OSError as exc:                    # ComfyUI closed or restarted: keep the other results
                res = {"ok": False, "error": "no answer from ComfyUI (%s)" % type(exc).__name__}
            sampler.stop()
            res.update({"round": rnd, "kind": kind, "place": place, "tier": args.tier,
                        "seconds": round(time.time() - started, 1), "card_peak_mib": sampler.peak_mib,
                        "stages": latest_stages(state_dir, started) if state_dir.is_dir() else []})
            res["problems"] = check_report(args.comfy_root, res["report"]) if res.get("ok") else []
            results.append(res)
            peak = max((s.get("peak_vram_gib") or 0 for s in res["stages"]), default=0)
            print("%-2d %-10s %-14s %-5s %7.1fs card %s MiB torch peak %.2f GiB %s" % (
                rnd, kind, place, "ok" if res.get("ok") and not res["problems"] else "FAIL",
                res["seconds"], res["card_peak_mib"], peak,
                "; ".join(res["problems"]) or res.get("error", "")), flush=True)
            args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    failed = [r for r in results if not r.get("ok") or r["problems"]]
    print("%d of %d runs passed; details in %s" % (len(results) - len(failed), len(results), args.out))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
