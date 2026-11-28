import pytest

from im4x_chain import audio_chain, cli, config


def _result(denoise_s, duration_s=120.0):
    return {"ok": True, "count": 1, "results": [{
        "ok": True, "file": "a.wav", "output": "a.wav", "duration_s": duration_s, "seconds": denoise_s,
        "before": {"lufs": -20, "true_peak_db": -3}, "after": {"lufs": -24, "true_peak_db": -6},
        "denoise": {"applied": True, "residual_max_db": -121, "residual_spread_db": 1,
                    "residual_bump_db": 1, "passed": True},
        "timings_s": {"denoise": denoise_s}}]}


@pytest.mark.parametrize("settings, denoise_s, duration_s, multires", [
    ("auto_speed = true", 24.0, 120.0, False),     # 0.2 s per second: slow
    ("auto_speed = true", 6.0, 120.0, None),       # 0.05: fast enough
    ("auto_speed = true", 3.0, 10.0, None),        # short file: tuning overhead, not measured
    ("", 24.0, 120.0, None),                       # option off
])
def test_slow_denoise_turns_multires_off(tmp_path, monkeypatch, settings, denoise_s, duration_s, multires):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"# mine\n[denoise]\n{settings}\n", encoding="utf-8")
    seen = {}

    def fake(paths, **opts):
        seen.update(opts)
        return _result(denoise_s, duration_s)

    monkeypatch.setattr(audio_chain, "process_files", fake)
    assert cli.main(["process", "a.wav", "--config", str(cfg)]) == 0
    assert seen["denoise_multires"] is None
    assert config.load(cfg)[0]["denoise"].get("multires") is multires
    assert cfg.read_text(encoding="utf-8").startswith("# mine\n")
    if multires is False:                           # the next run uses it
        assert cli.main(["process", "a.wav", "--config", str(cfg)]) == 0
        assert seen["denoise_multires"] is False
