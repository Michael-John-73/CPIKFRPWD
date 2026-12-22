"""Project paths and configuration for shared dependencies and data."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def shared_python(project_root=None) -> Path:
    """Find the Windows interpreter used by PAPER9 launchers and workers."""
    config = Path(project_root or PROJECT_ROOT) / "configs/python_runtime.json"
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    venv = Path(settings["venv"])
    if not venv.is_absolute():
        raise ValueError(f"Shared venv path must be absolute in {config}")
    executable = venv / "Scripts" / "python.exe"
    if not executable.is_file():
        raise FileNotFoundError(f"Shared Python is missing: {executable}")
    return executable.resolve()


def _storage_paths(project_root=None):
    root = Path(project_root or PROJECT_ROOT).resolve()
    config = root / "configs/data_storage.json"
    settings = json.loads(config.read_text(encoding="utf-8-sig")) if config.exists() else {}
    shared = Path(settings.get("dataset_root", root.parent / "DATA"))
    legacy_roots = tuple(Path(value) for value in settings.get("legacy_dataset_roots", ()))
    if not shared.is_absolute() or any(not path.is_absolute() for path in legacy_roots):
        raise ValueError("Shared dataset roots must be absolute")
    return shared.resolve(), legacy_roots


def shared_data_root(project_root=None):
    return _storage_paths(project_root)[0]


def _relocate(value, shared, legacy_roots):
    for previous in legacy_roots:
        if value.is_relative_to(previous):
            return shared / value.relative_to(previous)
    return value


def require_shared_image(path, project_root=None):
    shared, legacy_roots = _storage_paths(project_root)
    path = _relocate(Path(path), shared, legacy_roots).resolve()
    if path == shared or not path.is_relative_to(shared):
        raise ValueError("Image must be inside configured shared DATA root: " + str(path))
    return path


def recorded_image_path(path, project_root=None):
    """Resolve a saved image location after a configured data drive relocation."""
    shared, legacy_roots = _storage_paths(project_root)
    return _relocate(Path(path), shared, legacy_roots).resolve()


def require_local_path(path, project_root=None, allow_shared=False):
    root = Path(project_root or PROJECT_ROOT).resolve()
    value = Path(path)
    value = value if value.is_absolute() else root / value
    if allow_shared:
        shared, legacy_roots = _storage_paths(root)
        value = _relocate(value, shared, legacy_roots).resolve()
        if value.is_relative_to(shared):
            return value
    value = value.resolve()
    if value.is_relative_to(root):
        return value
    raise ValueError("Path outside project and explicitly configured shared data root: " + str(value))
