"""Sprint 0 gates: file hygiene, static dependencies, registry oracle, clean import.

All offline and GPU-free. Run with: python -m pytest
"""
from __future__ import annotations

import ast
import importlib.util
import socket
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".txt", ".yml", ".yaml", ".cfg", ".ini", ".js", ".html"}
TEXT_NAMES = {".comfyignore", ".gitignore", ".gitattributes"}


def _repo_files() -> list[Path]:
    """Tracked files plus new files not yet committed (ignored files skipped)."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO, capture_output=True, check=True,
    ).stdout.decode("utf-8")
    return [REPO / p for p in out.split("\0") if p and (REPO / p).is_file()]


def _text_files() -> list[Path]:
    return [p for p in _repo_files() if p.suffix.lower() in TEXT_SUFFIXES or p.name in TEXT_NAMES]


def test_text_files_are_utf8_without_bom():
    bad = []
    for path in _text_files():
        data = path.read_bytes()
        if data.startswith(b"\xef\xbb\xbf"):
            bad.append(f"{path.relative_to(REPO)}: BOM")
            continue
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            bad.append(f"{path.relative_to(REPO)}: {exc}")
    assert not bad, "\n".join(bad)


def test_no_zero_byte_text_files():
    empty = [str(p.relative_to(REPO)) for p in _text_files() if p.stat().st_size == 0]
    assert not empty, empty


def test_every_python_file_parses():
    bad = []
    for path in _repo_files():
        if path.suffix != ".py":
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            bad.append(f"{path.relative_to(REPO)}: {exc}")
    assert not bad, "\n".join(bad)


def _pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def _requirements() -> list[str]:
    lines = (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def test_dependencies_are_static_and_match_requirements():
    project = _pyproject()["project"]
    assert "dependencies" not in project.get("dynamic", []), "dependencies must be a static list"
    assert sorted(project["dependencies"]) == sorted(_requirements())


def test_torch_is_not_declared():
    names = [d.split(";")[0].split("[")[0].strip().lower() for d in _pyproject()["project"]["dependencies"]]
    for banned in ("torch", "torchvision", "torchaudio"):
        assert not any(n.startswith(banned) and not n[len(banned):len(banned) + 1].isalnum() for n in names)


def test_version_matches_package():
    ns: dict = {}
    exec((REPO / "dmm" / "version.py").read_text(encoding="utf-8"), ns)  # noqa: S102 -- test reads a constant
    assert ns["DMM_VERSION"] == _pyproject()["project"]["version"]


def test_comfyignore_excludes_dev_and_legacy_trees():
    lines = {ln.strip() for ln in (REPO / ".comfyignore").read_text(encoding="utf-8").splitlines()}
    for required in ("tests/", "scripts/", ".github/", "legacy_v37/"):
        assert required in lines, f".comfyignore is missing {required}"


def _load_oracle():
    spec = importlib.util.spec_from_file_location(
        "dmm_registry_scan_oracle", REPO / "scripts" / "dmm_registry_scan_oracle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registry_oracle_reports_zero_findings():
    pytest.importorskip("pathspec", reason="the oracle needs pathspec to honour .comfyignore")
    findings = _load_oracle().scan()
    assert findings == [], "\n".join(f"{f['file']}:{f['line']} {f['rule']} {f['text']}" for f in findings)


def test_pack_imports_without_network(monkeypatch):
    """Loading the pack must not open a socket or need ComfyUI to be present."""
    def _refuse(*_a, **_k):
        raise AssertionError("the pack opened a network connection at import time")

    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    name = "comfyui-data-media-machine"  # ComfyUI names the package after its folder
    spec = importlib.util.spec_from_file_location(
        name, REPO / "__init__.py", submodule_search_locations=[str(REPO)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
        assert isinstance(mod.NODE_CLASS_MAPPINGS, dict)
        # Every declared node must register; a silent import failure is a bug.
        assert set(mod.NODE_CLASS_MAPPINGS) == set(mod._NODE_MODULES)
        assert set(mod.NODE_DISPLAY_NAME_MAPPINGS) <= set(mod.NODE_CLASS_MAPPINGS)
        assert mod.DMM_VERSION == _pyproject()["project"]["version"]
    finally:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]


def test_shipped_code_uses_relative_imports_only():
    """Inside ComfyUI the pack is imported under its folder name, so an
    absolute ``import dmm`` / ``from dmm...`` fails there even though it works
    in tests."""
    import re

    bad = []
    for path in (REPO / "dmm").rglob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.match(r"\s*(from dmm[ .]|import dmm\b)", line):
                bad.append(f"{path.relative_to(REPO)}:{n}: {line.strip()}")
    assert not bad, "\n".join(bad)
