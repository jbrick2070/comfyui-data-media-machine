"""Fetch the voice (about 340 MB) that Data Media Machine reads its reports with.

    python custom_nodes/comfyui-data-media-machine/get_models.py
    python custom_nodes/comfyui-data-media-machine/get_models.py --qwen
    python custom_nodes/comfyui-data-media-machine/get_models.py --check

Run it once, with the Python that ComfyUI uses. The voice is all the default
report needs. ``--qwen`` also fetches Qwen3.5-4B (about 9.3 GB), which rewrites
the script more smoothly; without it the script comes from a template.

The nodes never download anything. Files come from public Hugging Face repos, no
account needed, at a fixed revision, and each one is checked against its SHA-256.
They go into the Hugging Face cache, where the nodes look for them.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dmm import hf_cache, model_pins  # noqa: E402

VOICE = "onnx-community/Kokoro-82M-v1.0-ONNX"
QWEN = "Qwen/Qwen3.5-4B"
QWEN_NEEDS = "transformers>=5.10.4,<6.0"


def is_right(path: Path, size: int, sha256: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(4 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest() == sha256


def on_disk(repo: str, revision: str, name: str, size: int, sha256: str) -> bool:
    """True when any Hugging Face cache folder already holds this exact file."""
    folder = "models--" + repo.replace("/", "--")
    return any(is_right(hub / folder / "snapshots" / revision / name, size, sha256)
               for hub in hf_cache.hub_cache_dirs())


def fetch(repo: str, revision: str, name: str, size: int, sha256: str) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit("This Python has no huggingface_hub, which fetches the files. Is it the Python that ComfyUI uses?\n"
                         "If it is, run this and try again:\n  %s"
                         % hf_cache.command_line(sys.executable, "-m", "pip", "install", "huggingface-hub")) from None

    got = Path(hf_hub_download(repo, name, revision=revision, cache_dir=str(hf_cache.hub_cache_dir())))
    if not is_right(got, size, sha256):     # a damaged cache entry: once more, from scratch
        got = Path(hf_hub_download(repo, name, revision=revision, cache_dir=str(hf_cache.hub_cache_dir()),
                                   force_download=True))
        if not is_right(got, size, sha256):
            raise SystemExit("%s does not match its SHA-256; nothing was accepted. Please try again later." % name)


def voice_note() -> str:
    """What keeps this Python from speaking with the voice, else ""."""
    from importlib import util

    if util.find_spec("kokoro_onnx") is not None:
        return ""
    if sys.version_info >= (3, 14):
        return ("The files are here, but this is Python %d.%d and the voice library, kokoro-onnx, has no version for it yet.\n"
                "ComfyUI has to run on Python 3.10 to 3.13 to make reports." % sys.version_info[:2])
    return ("The files are here, but this Python has no kokoro-onnx, the library that reads them. If ComfyUI uses another\n"
            "Python, all is well. If it uses this one, run:\n  %s"
            % hf_cache.command_line(sys.executable, "-m", "pip", "install", "kokoro-onnx>=0.6.1"))


def transformers_note() -> str:
    """What to do when the transformers library of this Python cannot run Qwen, else ""."""
    from importlib import metadata

    try:
        have = metadata.version("transformers")
    except metadata.PackageNotFoundError:
        have = ""
    number = tuple(int(n) for n in re.findall(r"\d+", have)[:3])
    if (5, 10, 4) <= number < (6,):
        return ""
    return ("Qwen also needs transformers 5.10.4 or newer; %s. Until then the script comes from a template.\n"
            "Other node packs use the same library, so check them after updating it with:\n"
            "  %s" % ("this Python has " + have if have else "this Python has none",
                      hf_cache.command_line(sys.executable, "-m", "pip", "install", QWEN_NEEDS)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch the models Data Media Machine needs")
    ap.add_argument("--qwen", action="store_true", help="also fetch Qwen3.5-4B, about 9.3 GB (optional)")
    ap.add_argument("--check", action="store_true", help="only say what is missing; download nothing")
    args = ap.parse_args(argv)

    hf_cache.pin_hf_home()
    missing = 0
    for repo in [VOICE] + ([QWEN] if args.qwen else []):
        revision, files = model_pins.HF_PINS[repo]
        wanted = [f for f in files if not on_disk(repo, revision, *f)]
        print("%s: %d of %d files here" % (repo, len(files) - len(wanted), len(files)))
        missing += len(wanted)
        if args.check:
            continue
        for i, (name, size, sha256) in enumerate(wanted, 1):
            print("  %d/%d  %s (%.1f MB)" % (i, len(wanted), name, size / 1e6), flush=True)
            fetch(repo, revision, name, size, sha256)
    if args.qwen and transformers_note():
        print(transformers_note())
    if args.check and missing:
        print("%d files to fetch. Run this again without --check." % missing)
        return 1
    if voice_note():
        print(voice_note())
        return 1
    print("Ready. Open a Data Media Machine workflow in ComfyUI and press Run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
