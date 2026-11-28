import pytest

from im4x_chain import cli, config, rx_plugins as rx


@pytest.mark.parametrize("old_rx", [
    "",
    "[rx] # paths\nvst3_dirs = [\n  'old folder',\n] # keep this comment\n\n",
    "rx = { vst3_dirs = ['old folder'] }\n\n",
    "rx.vst3_dirs = ['old folder']\n\n",
])
def test_save_changes_only_rx_dirs(tmp_path, old_rx):
    cfg = tmp_path / "config.toml"
    other_settings = (
        "# User settings\n"
        "[process]\n"
        "jobs = 1 # keep serial\n\n"
        "[[plugins]]\n"
        "name = 'De-ess'\n"
        "after = 'start'\n"
        "[plugins.settings]\n"
        "'My parameter' = -16 # retain this comment\n"
    )
    cfg.write_bytes((old_rx + other_settings).encode("utf-8"))
    old, _ = config.load(cfg)

    dirs = [str(tmp_path / "Плагины RX"), str(tmp_path / "More VST3")]
    config.save_rx_paths(cfg, dirs=dirs)
    new, _ = config.load(cfg)
    assert new == (old | {"rx": {"vst3_dirs": dirs}})
    saved = cfg.read_bytes().decode("utf-8")
    assert other_settings in saved
    if "keep this comment" in old_rx:
        assert "# keep this comment" in saved
    config.save_rx_paths(cfg, dirs=dirs)
    assert cfg.read_bytes().decode("utf-8") == saved


def test_save_creates_a_config_with_only_rx_settings(tmp_path):
    cfg = tmp_path / "im4x-chain" / "config.toml"
    assert not cfg.exists()
    config.save_rx_paths(cfg, dirs=[])
    assert config.load(cfg)[0] == {"rx": {"vst3_dirs": []}}


def test_setup_rx_saves_two_folders_and_reads_them_on_next_run(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("IZOTOPE_RX_VST3_DIR", raising=False)
    monkeypatch.setattr(rx, "_system_vst3_dirs", lambda: ())
    first = tmp_path / "Плагины RX"
    second = tmp_path / "Second VST3"
    first.mkdir()
    second.mkdir()
    (first / rx.DECLICK_PLUGIN).touch()
    (second / rx.DEPLOSIVE_PLUGIN).touch()
    cfg = tmp_path / "config.toml"
    original = b"[denoise]\nreduction_db = 15\n"
    cfg.write_bytes(original)

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.chdir(tmp_path)
    replies = iter(["no such folder", f'"{first}"', str(second), str(first), ""])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
    cmd = ["setup-rx", "--config", str(cfg)]
    assert cli.main(cmd) == 0
    result = capsys.readouterr()
    assert "Путь не найден" in result.err
    assert "RX 12 Spectral De-noise: Не найден" in result.out
    assert str(first / rx.DECLICK_PLUGIN) in result.out
    assert str(second / rx.DEPLOSIVE_PLUGIN) in result.out
    assert config.load(cfg)[0] == {
        "denoise": {"reduction_db": 15.0},
        "rx": {"vst3_dirs": [str(first), str(second)]},
    }
    assert original in cfg.read_bytes()

    saved = cfg.read_bytes()
    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    assert cli.main(cmd) == 0
    assert cfg.read_bytes() == saved
    assert str(first) in capsys.readouterr().out

    replies = iter(["c", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
    assert cli.main(cmd) == 0
    assert cfg.read_bytes() == saved

    replies = iter(["c", str(second), ""])
    assert cli.main(cmd) == 0
    assert config.load(cfg)[0]["rx"]["vst3_dirs"] == [str(second)]

    assert cli.main([*cmd, "--vst3-dir", str(second), "--vst3-dir", str(first)]) == 0
    assert config.load(cfg)[0]["rx"]["vst3_dirs"] == [str(second), str(first)]
    assert cli.main([*cmd, "--clear"]) == 0
    assert config.load(cfg)[0]["rx"]["vst3_dirs"] == []


def test_setup_rx_probe_reports_loader_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("IZOTOPE_RX_VST3_DIR", raising=False)
    monkeypatch.setattr(rx, "_system_vst3_dirs", lambda: ())
    for plugin in rx.BUILTIN_PLUGINS:
        (tmp_path / plugin).touch()

    def load(path):
        if path.name == rx.DEPLOSIVE_PLUGIN:
            raise RuntimeError("test load error")

    monkeypatch.setattr(rx, "_load", load)
    cfg = tmp_path / "config.toml"
    assert cli.main(["setup-rx", "--config", str(cfg), "--vst3-dir", str(tmp_path), "--probe"]) == 1
    result = capsys.readouterr().out
    assert "RX 12 De-plosive: Ошибка загрузки" in result
    assert str(tmp_path / rx.DEPLOSIVE_PLUGIN) in result
    assert "test load error" in result
    assert "RX 12 Mouth De-click: Загружен" in result
    assert config.load(cfg)[0]["rx"]["vst3_dirs"] == [str(tmp_path)]


def test_setup_rx_picks_exact_plugin_and_uses_it_in_preflight(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("IZOTOPE_RX_VST3_DIR", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    first = tmp_path / "A standard"
    second = tmp_path / "Модули RX"
    first.mkdir()
    second.mkdir()
    automatic = first / rx.DEPLOSIVE_PLUGIN
    chosen = second / rx.DEPLOSIVE_PLUGIN
    automatic.touch()
    chosen.touch()
    monkeypatch.setattr(rx, "_system_vst3_dirs", lambda: (first, second))
    cfg = tmp_path / "config.toml"
    cfg.write_text("[stages]\ndeclick = false\ndenoise = false\n", encoding="utf-8")

    replies = iter([str(chosen), ""])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
    setup = ["setup-rx", "--config", str(cfg)]
    assert cli.main(setup) == 0
    assert "(ручной выбор)" in capsys.readouterr().out
    assert config.load(cfg)[0]["rx"] == {"vst3_files": [str(chosen)]}

    loaded = []
    monkeypatch.setattr(rx, "_default_state", loaded.append)
    check = ["check-rx", "--config", str(cfg)]
    assert cli.main(check) == 0
    assert loaded == [chosen]

    chosen.unlink()
    assert cli.main(check) == 1
    assert str(chosen) in capsys.readouterr().err
    assert loaded == [chosen]

    replies = iter(["c", ""])
    assert cli.main(setup) == 0
    assert config.load(cfg)[0]["rx"]["vst3_files"] == []
    assert cli.main(check) == 0
    assert loaded == [chosen, automatic]
