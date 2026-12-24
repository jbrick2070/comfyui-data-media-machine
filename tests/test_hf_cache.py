"""The HF_HOME chooser (one cache folder) and the local snapshot finder."""
from __future__ import annotations

from dmm import hf_cache


def _choose(**kw):
    logs = []
    base = dict(platform="win32", registry_value=None, hub_cache=None, legacy_hub_cache=None,
                long_paths_enabled=False, user_cache="C:\\u\\.cache\\huggingface",
                write_probe=lambda p: True, log_fn=logs.append)
    base.update(kw)
    return hf_cache.choose_hf_home(base.pop("adjacent", "C:\\c\\models\\huggingface"), 40, **base), logs


def test_registry_value_wins_when_it_fits():
    assert _choose(registry_value="D:\\hf")[0] == "D:\\hf"


def test_too_long_values_are_refused_and_logged():
    long = "C:\\" + "x" * 60
    chosen, logs = _choose(registry_value=long, hub_cache=long, adjacent=long)
    assert chosen == "C:\\u\\.cache\\huggingface"
    assert len(logs) == 3 and all("characters" in m for m in logs)
    assert not any("x" * 60 in m for m in logs)  # lengths are logged, not paths


def test_long_paths_enabled_admits_adjacent():
    long = "C:\\" + "x" * 60
    assert _choose(adjacent=long, long_paths_enabled=True)[0] == long


def test_posix_takes_models_adjacent():
    assert _choose(platform="linux", adjacent="/opt/comfy/models/huggingface")[0] == "/opt/comfy/models/huggingface"


def test_a_models_folder_that_cannot_be_written_to_gives_way_to_the_user_cache():
    for system in ("linux", "win32"):
        chosen, logs = _choose(platform=system, write_probe=lambda p: ".cache" in p)
        assert chosen == "C:\\u\\.cache\\huggingface" and "write probe" in logs[0]
    assert _choose(write_probe=lambda p: False)[0] is None


def test_the_command_in_the_log_can_be_pasted(monkeypatch):
    """PowerShell takes a quoted program for a piece of text, unless an ampersand stands before it."""
    monkeypatch.setattr(hf_cache.sys, "platform", "win32")
    line = hf_cache.command_line
    assert line("C:\\py\\python.exe", "C:\\my nodes\\get_models.py", "--qwen") == 'C:\\py\\python.exe "C:\\my nodes\\get_models.py" --qwen'
    assert line("C:\\Users\\Jane Doe\\python.exe", "x.py") == '& "C:\\Users\\Jane Doe\\python.exe" x.py'
    monkeypatch.setattr(hf_cache.sys, "platform", "linux")
    assert line("/home/jane doe/python", "x.py") == '"/home/jane doe/python" x.py'


def test_nothing_fits_leaves_it_unset():
    long = "C:\\" + "x" * 60
    assert _choose(adjacent=long, user_cache=long)[0] is None


def test_room_matches_longest_tail():
    assert hf_cache.ROOM == 259 - 124 - 1


def test_pin_leaves_operator_value(monkeypatch):
    monkeypatch.setenv("HF_HOME", "/somewhere/hf")
    assert hf_cache.pin_hf_home() == "/somewhere/hf"


def test_the_nodes_look_where_the_download_script_puts_the_files(tmp_path, monkeypatch):
    """get_models.py runs in a process of its own, so what it sets there ComfyUI never sees."""
    for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hf_cache, "_user_hf_cache", lambda: str(tmp_path / "user"))
    monkeypatch.setattr(hf_cache, "_models_beside", lambda here: str(tmp_path / "comfy" / "models" / "huggingface"))
    monkeypatch.setattr(hf_cache, "_long_paths_enabled", lambda: True)
    nodes_look_in = hf_cache.hub_cache_dirs()
    hf_cache.pin_hf_home()
    assert hf_cache.hub_cache_dir() in nodes_look_in and "comfy" in str(hf_cache.hub_cache_dir())
    monkeypatch.delenv("HF_HOME")
    snap = tmp_path / "comfy" / "models" / "huggingface" / "hub" / "models--org--voice" / "snapshots" / ("c" * 40)
    snap.mkdir(parents=True)
    (snap / "voice.onnx").write_bytes(b"x")
    assert hf_cache.local_snapshot("org/voice", ("voice.onnx",)) == snap


def test_local_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--org--name"
    snap = repo / "snapshots" / ("b" * 40)
    snap.mkdir(parents=True)
    assert hf_cache.local_snapshot("org/name", ("config.json",)) is None
    (snap / "config.json").write_text("{}", encoding="utf-8")
    assert hf_cache.local_snapshot("org/name", ("config.json",)) == snap


def _snapshot(hub, repo="models--org--name"):
    snap = hub / repo / "snapshots" / ("b" * 40)
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    return snap


def test_local_snapshot_looks_past_hf_hub_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "user"))
    in_user = _snapshot(tmp_path / "user" / "huggingface" / "hub")
    assert hf_cache.local_snapshot("org/name") == in_user
    in_home = _snapshot(tmp_path / "hf" / "hub")
    assert hf_cache.local_snapshot("org/name") == in_home
    in_hub_cache = _snapshot(tmp_path / "hf")
    assert hf_cache.local_snapshot("org/name") == in_hub_cache


def test_new_files_still_go_where_huggingface_hub_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "a"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "b"))
    assert hf_cache.hub_cache_dirs()[:2] == [tmp_path / "a", tmp_path / "b" / "hub"]
    assert hf_cache.hub_cache_dir() == tmp_path / "a"
