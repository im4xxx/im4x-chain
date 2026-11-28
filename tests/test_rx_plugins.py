from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from im4x_chain import config, rx_plugins as rx
from im4x_chain.cli import main


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.delenv("IZOTOPE_RX_VST3_DIR", raising=False)
    system = tmp_path / "System VST3"
    monkeypatch.setattr(rx, "_system_vst3_dirs", lambda: (system,))
    return system


def install(root, filename, *, bundle=False):
    path = root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if bundle:
        path.mkdir()
    else:
        path.touch()
    return path


def test_diagnostics_resolve_each_module_in_priority_order(tmp_path, roots, monkeypatch):
    env = tmp_path / "Override"
    first = tmp_path / "Мои плагины"
    second = tmp_path / "Other RX"
    monkeypatch.setenv("IZOTOPE_RX_VST3_DIR", str(env))
    install(env, rx.DENOISE_PLUGIN.replace("12", "11"))
    denoise = install(first / "iZotope" / "RX", rx.DENOISE_PLUGIN, bundle=True)
    install(second, rx.DENOISE_PLUGIN)
    declick = install(env / "iZotope", rx.DECLICK_PLUGIN)
    install(first, rx.DECLICK_PLUGIN)
    install(second, rx.DECLICK_PLUGIN)
    install(denoise / "Contents", rx.DEPLOSIVE_PLUGIN)
    deplosive = install(roots, rx.DEPLOSIVE_PLUGIN)
    monkeypatch.chdir(tmp_path)

    reports = rx.diagnose_rx_plugins([first.name, second, first])
    assert [result["path"] for result in reports] == [str(denoise), str(declick), str(deplosive)]
    assert [result["checked_dirs"] for result in reports] == [
        [str(env), str(first)], [str(env)], [str(env), str(first), str(second), str(roots)],
    ]
    assert all(result["status"] == "found" and result["error"] is None for result in reports)


def test_probe_is_opt_in_and_reports_loading_errors(tmp_path, roots, monkeypatch):
    denoise = install(tmp_path, rx.DENOISE_PLUGIN)
    declick = install(tmp_path, rx.DECLICK_PLUGIN, bundle=True)
    install(roots, rx.DEPLOSIVE_PLUGIN.replace("12", "11"))
    calls = []

    def load_plugin(path):
        calls.append(path)
        if path == str(declick):
            raise RuntimeError("mock license error")
        return object()

    monkeypatch.setitem(sys.modules, "pedalboard", SimpleNamespace(load_plugin=load_plugin))
    reports = rx.diagnose_rx_plugins([tmp_path])
    assert [result["status"] for result in reports] == ["found", "found", "not_found"]
    assert calls == []
    reports = rx.diagnose_rx_plugins([tmp_path], probe=True)
    assert calls == [str(denoise), str(declick)]
    assert [result["status"] for result in reports] == ["loaded", "found", "not_found"]
    assert reports[1]["error"] == "RuntimeError: mock license error"
    assert reports[2]["path"] is None
    assert rx.DEPLOSIVE_PLUGIN in reports[2]["error"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows system paths")
def test_windows_default_roots(tmp_path, monkeypatch):
    common, local = tmp_path / "Shared", tmp_path / "User"
    monkeypatch.setenv("CommonProgramFiles", str(common))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.delenv("IZOTOPE_RX_VST3_DIR", raising=False)
    system = common / "VST3"
    user = local / "Programs" / "Common" / "VST3"
    denoise = install(system / "iZotope", rx.DENOISE_PLUGIN)
    declick = install(user, rx.DECLICK_PLUGIN)
    reports = rx.diagnose_rx_plugins()
    assert reports[0]["path"] == str(denoise)
    assert reports[1]["path"] == str(declick)
    assert reports[2]["checked_dirs"] == [str(system), str(user)]


def test_plugins_command_and_parameter_lookup_share_extra_plugin_priority(tmp_path, roots, capsys, monkeypatch):
    first = tmp_path / "Extra VST3"
    second = tmp_path / "Other VST3"
    install(first, "RX 10 De-ess.vst3")
    chosen = install(first / "iZotope", "RX 11 De-ess.vst3")
    rx12 = install(second, "RX 12 De-ess.vst3")
    install(first, "RX 12 Monitor.vst3")
    cfg = tmp_path / "config.toml"
    cfg.write_text(config.dump({"rx": {"vst3_dirs": [str(first), str(second)]}}), encoding="utf-8")

    calls = []

    def load_plugin(path):
        calls.append(path)
        return SimpleNamespace(raw_state=b"test state")

    monkeypatch.setitem(sys.modules, "pedalboard", SimpleNamespace(load_plugin=load_plugin))
    monkeypatch.setattr(rx, "_unpack", lambda _raw: ({}, {
        "DSP State": {"Value": {"DSP Elements": {"Value": {}}}},
    }))
    monkeypatch.setattr(rx, "_pack", lambda _ctx, _state: b"new state")
    snap = {}

    def render(path, raw, audio, sr):
        snap["path"] = path
        return audio

    monkeypatch.setattr(rx, "_render", render)
    assert main(["plugins", "--config", str(cfg)]) == 0
    assert str(chosen) in capsys.readouterr().out
    assert calls == []
    assert main(["plugins", "DE-ESS", "--config", str(cfg)]) == 0
    assert str(chosen) in capsys.readouterr().out
    assert calls == [str(chosen)]
    dirs = config.load(cfg)[0]["rx"]["vst3_dirs"]
    _, info = rx.rx_plugin(np.zeros(4), 48000, "De-ess", vst3_dirs=dirs)
    assert snap["path"] == chosen
    assert info["plugin"] == chosen.name
    assert rx.plugin_path(rx12.name, dirs) == rx12
    assert "Monitor" not in rx.available_plugin_paths(dirs)


@pytest.mark.parametrize(("stage", "filename"), [
    ("denoise", rx.DENOISE_PLUGIN), ("declick", rx.DECLICK_PLUGIN), ("deplosive", rx.DEPLOSIVE_PLUGIN),
])
def test_cli_process_passes_diagnosed_path_to_pedalboard(tmp_path, roots, monkeypatch, capsys, stage, filename):
    vst3_dir = tmp_path / "Мои плагины"
    expected = install(vst3_dir / "iZotope", filename, bundle=True)
    install(roots, filename)
    src = tmp_path / "voice.wav"
    sf.write(src, np.ones(4800) * 0.05, 48000)
    cfg = tmp_path / "config.toml"
    cfg.write_text(config.dump({
        "rx": {"vst3_dirs": [str(vst3_dir)]},
        "stages": {name: name == stage for name in config.STAGES},
        "deplosive": {"frequency_limit_hz": 100.0},
    }), encoding="utf-8")

    calls = []

    def load_plugin(path):
        calls.append(path)
        raise RuntimeError("mock stop after reaching pedalboard")

    monkeypatch.setitem(sys.modules, "pedalboard", SimpleNamespace(load_plugin=load_plugin))
    monkeypatch.setattr(rx, "_noise_sample", lambda *args: (np.ones(2048), []))
    report = next(d for d in rx.diagnose_rx_plugins([vst3_dir]) if d["name"] == expected.stem)
    assert main(["process", str(src), "--config", str(cfg), "--jobs", "1"]) == 1
    assert "mock stop after reaching pedalboard" in capsys.readouterr().err
    assert calls == [report["path"]] == [str(expected)]


def test_rx_dirs_config_requires_strings(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("[rx]\nvst3_dirs = [42]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list of strings"):
        config.load(cfg)
