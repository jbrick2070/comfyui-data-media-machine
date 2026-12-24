"""Fetch the model files Data Media Machine needs, once, outside ComfyUI.

    python scripts/dmm_provision.py --comfy-root C:\\ComfyUI --tier 16gb
    python scripts/dmm_provision.py --comfy-root C:\\ComfyUI --tier 8gb_lite --no-llm
    python scripts/dmm_provision.py --comfy-root C:\\ComfyUI --tier 16gb --verify-only

This is the only part of DMM that downloads anything.  The nodes never fetch a
model; they look on disk and, if something is missing, tell you to run this.

Every file is pinned: a fixed repo revision, an exact size and a SHA-256
digest.  Downloads go to ``<name>.part``, are hashed while they stream, and
are renamed into place only when size and digest match.  An interrupted file
resumes.  All sources are ungated Hugging Face repos, so no token is needed.

A video model you already have is found wherever ComfyUI itself would find it:
``<comfy-root>/models``, plus every folder in ``extra_model_paths.yaml``.  If
ComfyUI is started with ``--extra-model-paths-config FILE`` (ComfyUI Desktop does
this), pass the same option here.  Kokoro and Qwen are looked for in every
Hugging Face cache folder: HF_HUB_CACHE, HF_HOME/hub and ~/.cache/huggingface/hub.

Where new files go:
  * video weights  -> <comfy-root>/models/<folder>/<file>   (ComfyUI's own layout)
  * Kokoro voice   -> the Hugging Face cache (HF_HOME / HF_HUB_CACHE, or ~/.cache/huggingface)
  * Qwen3.5-4B     -> the Hugging Face cache (skip with --no-llm)

Run it with ComfyUI's Python, as the same user and with the same HF_HOME.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from importlib import import_module
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from dmm_workflows import TIERS, load_pack  # noqa: E402
from get_models import transformers_note  # noqa: E402

HF = "https://huggingface.co"
CHUNK = 4 * 2**20
KOKORO_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"
QWEN_REPO = "Qwen/Qwen3.5-4B"


def _mod(name: str):
    return import_module(load_pack().__name__ + "." + name)


def comfy_folders(comfy_root: Path, extra_configs=()):
    """ComfyUI's own ``folder_paths``, with the extra model folders loaded the
    way its main.py loads them. None when ``comfy_root`` has only a models/ folder."""
    if not (comfy_root / "folder_paths.py").is_file():
        if extra_configs:
            raise SystemExit("--extra-model-paths-config needs --comfy-root to be the folder with ComfyUI's main.py")
        return None
    sys.path.insert(0, str(comfy_root.resolve()))
    try:
        folder_paths = import_module("folder_paths")
        load_config = import_module("utils.extra_config").load_extra_path_config
    except ImportError as exc:
        raise SystemExit("could not read ComfyUI's model folders (%s); run this with ComfyUI's Python" % exc) from exc
    default = comfy_root / "extra_model_paths.yaml"
    for config in ([default] if default.is_file() else []) + [Path(c) for c in extra_configs]:
        if not config.is_file():
            raise SystemExit("no such model paths file: %s" % config)
        load_config(str(config))
    return folder_paths


def locate(entry, comfy_root: Path, folders=None) -> Path:
    """The file ComfyUI would load for ``entry``, else where to put a new one."""
    for key in entry.keys() if folders is not None else ():
        hit = folders.get_full_path(key, entry.name)
        if hit:
            return Path(hit)
    return comfy_root / "models" / entry.subfolder / entry.name


def resolve_url(repo: str, revision: str, path: str) -> str:
    return "%s/%s/resolve/%s/%s" % (HF, repo, revision, urllib.parse.quote(path))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, size: int, sha: str) -> str:
    """'' when the file is right, else what is wrong."""
    if not path.is_file():
        return "missing"
    got = path.stat().st_size
    if got != size:
        return "size %d, expected %d" % (got, size)
    if sha256_of(path) != sha:
        return "SHA-256 does not match the pin"
    return ""


def download(url: str, dest: Path, size: int, sha: str, attempts: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        headers = {"User-Agent": "dmm-provision"}
        if have:
            headers["Range"] = "bytes=%d-" % have
        try:
            req = urllib.request.Request(url, headers=headers)  # noqa: S310 - fixed https host
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https host
                if have and resp.status != 206:
                    have = 0  # server ignored the range: start over
                mode = "ab" if have else "wb"
                done, last = have, 0.0
                with open(part, mode) as fh:
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        if time.time() - last > 2:
                            last = time.time()
                            print("\r    %5.1f%% of %.2f GB" % (100.0 * done / size, size / 1e9),
                                  end="", flush=True)
            print("\r    100.0%% of %.2f GB" % (size / 1e9))
        except (urllib.error.URLError, OSError) as exc:
            print("\n    attempt %d failed: %s" % (attempt, exc))
            time.sleep(min(30, 2 ** attempt))
            continue
        problem = verify(part, size, sha)
        if not problem:
            os.replace(part, dest)
            return
        print("    downloaded file is wrong (%s); starting again" % problem)
        part.unlink()
    raise SystemExit("could not fetch %s after %d attempts" % (dest.name, attempts))


def best_cache(hubs, repo: str, revision: str, files) -> Path:
    """The cache folder that already holds most of ``repo``; the first one on a tie."""
    def have(repo_dir: Path) -> int:
        found = ((repo_dir / "snapshots" / revision / path, size) for path, size, _sha in files)
        return sum(size for f, size in found if f.is_file() and f.stat().st_size == size)

    return max((hub / ("models--" + repo.replace("/", "--")) for hub in hubs), key=have)


def plan(comfy_root: Path, tiers, with_voice: bool, with_llm: bool, folders=None, with_pictures: bool = False) -> list:
    """[(label, url, dest, size, sha, ref_file_or_None)]"""
    weights = _mod("dmm._video.weights")
    jobs, seen = [], set()
    for group in [weights.files_for(tier) for tier in tiers] + ([weights.still_downloads()] if with_pictures else []):
        for e in group:
            if e.sha256 == weights.TO_PIN:
                raise SystemExit("%s has no SHA-256 pin yet; refusing to fetch it" % e.name)
            dest = locate(e, comfy_root, folders)
            if dest in seen:
                continue
            seen.add(dest)
            jobs.append((e.name, resolve_url(e.repo, e.revision, e.repo_path), dest, e.size, e.sha256, None))
    pins = _mod("dmm.model_pins").HF_PINS
    hubs = _mod("dmm.hf_cache").hub_cache_dirs()
    for repo, wanted in ((KOKORO_REPO, with_voice), (QWEN_REPO, with_llm)):
        if not wanted:
            continue
        revision, files = pins[repo]
        repo_dir = best_cache(hubs, repo, revision, files)
        for path, size, sha in files:
            dest = repo_dir / "snapshots" / revision / path
            if repo == KOKORO_REPO and not dest.is_file():      # DMM Voice also reads this folder
                own = comfy_root / "models" / "TTS" / "KokoroTTS" / path
                if own.is_file() and own.stat().st_size == size:
                    jobs.append((repo + "/" + path, resolve_url(repo, revision, path), own, size, sha, None))
                    continue
            jobs.append((repo + "/" + path, resolve_url(repo, revision, path), dest, size, sha,
                         (repo_dir / "refs" / "main", revision)))
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch and verify DMM model files (pinned by SHA-256)")
    ap.add_argument("--comfy-root", type=Path, required=True, help="the ComfyUI folder (main.py, models/)")
    ap.add_argument("--extra-model-paths-config", metavar="FILE", nargs="+", action="extend", default=[],
                    help="extra model paths file(s), as given to ComfyUI; <comfy-root>/extra_model_paths.yaml is always read")
    ap.add_argument("--tier", choices=TIERS, action="append", help="video tier(s); default 16gb")
    ap.add_argument("--no-video", action="store_true", help="skip the video weights")
    ap.add_argument("--no-voice", action="store_true", help="skip Kokoro")
    ap.add_argument("--no-llm", action="store_true", help="skip Qwen3.5-4B (narration then uses the template)")
    ap.add_argument("--ai-pictures", action="store_true", help="also fetch Z-Image Turbo, for ai_pictures in DMM Scene Source")
    ap.add_argument("--verify-only", action="store_true", help="check what is on disk; download nothing")
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    args = ap.parse_args(argv)
    folders = comfy_folders(args.comfy_root, args.extra_model_paths_config)
    if folders is None and not (args.comfy_root / "models").is_dir():
        raise SystemExit("no models/ folder under %s; is that the ComfyUI folder?" % args.comfy_root)

    tiers = [] if args.no_video else (args.tier or ["16gb"])
    jobs = plan(args.comfy_root, tiers, not args.no_voice, not args.no_llm, folders, args.ai_pictures)
    total = sum(j[3] for j in jobs)
    print("%d files, %.1f GB in all" % (len(jobs), total / 1e9))
    if not args.no_llm and transformers_note():
        print(transformers_note())
    bad = []
    for label, url, dest, size, sha, ref in jobs:
        if dest.is_file() and dest.stat().st_size == size:
            problem = verify(dest, size, sha) if args.verify_only else ""
            if not problem:
                print("  ok       %s" % label)
                if ref and not (args.dry_run or args.verify_only):      # a check writes nothing
                    ref[0].parent.mkdir(parents=True, exist_ok=True)
                    ref[0].write_text(ref[1], encoding="utf-8")
                continue
        else:
            problem = verify(dest, size, sha)
        if args.verify_only or args.dry_run:
            if problem == "missing":
                print("  missing  %s (%.1f MB)" % (label, size / 1e6))
            else:
                print("  bad      %s (%s) at %s" % (label, problem, dest))
            bad.append((label, size))
            continue
        print("  fetch    %s (%.2f GB)" % (label, size / 1e9))
        download(url, dest, size, sha)
        if ref:
            ref[0].parent.mkdir(parents=True, exist_ok=True)
            ref[0].write_text(ref[1], encoding="utf-8")
    if bad:
        print("%d file(s) missing or wrong, %.2f GB to fetch" % (len(bad), sum(b[1] for b in bad) / 1e9))
        return 1
    print("all files present and verified" if args.verify_only else "done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
