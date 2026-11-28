"""Configure RX VST3 paths from the terminal."""

from __future__ import annotations

import sys
from pathlib import Path

from im4x_chain import config, rx_plugins

_STATUS = {"not_found": "Не найден", "found": "Найден", "loaded": "Загружен"}


def _path(value: str) -> Path:
    value = value.strip().strip("\"'")   # paths pasted from Explorer come quoted
    path = Path(value).expanduser().absolute()
    if not value or not path.exists():
        raise ValueError(f"Путь не найден: {value!r}")
    return path


def _show_modules(dirs: list[str], *, probe: bool, files: list[str]) -> bool:
    if probe:
        print("\nПроверяем загрузку модулей RX 12…", flush=True)
    results = rx_plugins.diagnose_rx_plugins(dirs, probe=probe, vst3_files=files)
    manual = {Path(file).stem.casefold() for file in files}
    print("\nВстроенные модули RX 12")
    for module in reversed(results):
        status = "Ошибка загрузки" if module["status"] == "found" and module["error"] else _STATUS[module["status"]]
        print(f"  {module['name']}: {status}" + (" (ручной выбор)" if module["name"].casefold() in manual else ""))
        if module["path"]:
            print(f"    {module['path']}")
        if module["error"] and (module["path"] or module["name"].casefold() in manual):
            print(f"    {module['error']}")
    expected = "loaded" if probe else "found"
    return all(module["status"] == expected for module in results)


def _configure(saved: list[str], files: list[str]) -> tuple[list[str], list[str]] | None:
    dirs, manual = saved.copy(), {Path(file).name.casefold(): file for file in files}
    builtin = {name.casefold() for name in rx_plugins.BUILTIN_PLUGINS}
    _show_modules(dirs, probe=False, files=files)
    while True:
        if dirs:
            print("\nДополнительные папки VST3: " + "; ".join(dirs))
        answer = input("\nПуть к папке VST3 или к файлу RX 12 *.vst3 | p — проверить загрузку | "
                       "c — сбросить на автопоиск | Enter — сохранить | q — отменить: ").strip()
        if not answer:
            return dirs, list(manual.values())
        if answer.lower() == "q":
            return None
        if answer.lower() == "p":
            _show_modules(dirs, probe=True, files=list(manual.values()))
            continue
        if answer.lower() == "c":
            dirs, manual = [], {}
        else:
            try:
                path = _path(answer)
            except ValueError as exc:
                print(exc, file=sys.stderr)
                continue
            if path.name.casefold() in builtin:
                manual[path.name.casefold()] = str(path)
            elif path.is_dir() and path.suffix.lower() != ".vst3":
                if str(path) not in dirs:
                    dirs.append(str(path))
            else:
                print("Нужна папка или один из файлов: " + ", ".join(rx_plugins.BUILTIN_PLUGINS), file=sys.stderr)
                continue
        _show_modules(dirs, probe=False, files=list(manual.values()))


def run(config_file: str | None, dirs: list[str] | None, *, clear: bool, probe: bool) -> int:
    path = config.config_path(config_file)
    interactive = dirs is None and not clear and not probe and sys.stdin.isatty()
    try:
        settings, _ = config.load(path) if path.exists() else ({}, None)
        saved = settings.get("rx", {}).get("vst3_dirs", [])
        files = settings.get("rx", {}).get("vst3_files", [])
        new_dirs = new_files = None
        if clear:
            new_dirs = []
        elif dirs is not None:
            new_dirs = list(dict.fromkeys(str(_path(folder)) for folder in dirs))
        elif interactive and (changes := _configure(saved, files)) is not None:
            new_dirs, new_files = changes
        new_dirs = None if new_dirs == saved else new_dirs
        new_files = None if new_files == files else new_files
        if new_dirs is not None or new_files is not None:
            config.save_rx_paths(path, dirs=new_dirs, files=new_files)
            print(f"Настройки RX сохранены в {path}")
        if interactive:
            return 0
        saved = saved if new_dirs is None else new_dirs
        print("Порядок поиска VST3:")
        for folder in rx_plugins.vst3_search_dirs(saved):
            print(f"  {folder}")
        return int(not _show_modules(saved, probe=probe, files=files) and probe)
    except OSError as exc:
        raise ValueError(f"Не удалось прочитать или сохранить настройки RX: {exc}") from exc
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print("\nНастройка RX прервана.", file=sys.stderr)
        return 130
