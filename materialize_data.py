"""I verify and extract the identical data files from the repository or Zenodo ZIP."""

import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inside(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError(f"Invalid package path: {relative}")
    return path


def materialize() -> None:
    manifest = json.loads((ROOT / "data/payload.json").read_text(encoding="utf-8"))
    archive = ROOT / ".payload.zip"
    temporary = ROOT / ".payload.zip.part"
    try:
        with temporary.open("wb") as stream:
            for part in manifest["parts"]:
                path = inside(part["file"])
                if path.stat().st_size != part["bytes"] or digest(path) != part["sha256"]:
                    raise ValueError(f"Invalid data part: {path.name}")
                with path.open("rb") as source:
                    shutil.copyfileobj(source, stream, length=1024 * 1024)
        if temporary.stat().st_size != manifest["archive_bytes"] or digest(temporary) != manifest["archive_sha256"]:
            raise ValueError("The assembled data archive differs from the manifest")
        temporary.replace(archive)
        with ZipFile(archive) as bundle:
            members = manifest["members"]
            if len(bundle.infolist()) != len(members) or set(bundle.namelist()) != set(members):
                raise ValueError("Unexpected or duplicate member in the data archive")
            for relative, item in members.items():
                path = inside(relative)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    output = path.with_name(path.name + ".extract")
                    try:
                        with bundle.open(relative) as source, output.open("wb") as target:
                            shutil.copyfileobj(source, target, length=1024 * 1024)
                        if output.stat().st_size != item["bytes"] or digest(output) != item["sha256"]:
                            raise ValueError(f"Extracted file differs: {relative}")
                        output.replace(path)
                    finally:
                        output.unlink(missing_ok=True)
                elif path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
                    raise ValueError(f"Existing file differs: {relative}. Restore it in a fresh checkout.")
        print(f"[ECHO] Verified and materialized {len(members)} data files.")
    finally:
        temporary.unlink(missing_ok=True)
        archive.unlink(missing_ok=True)


if __name__ == "__main__":
    materialize()
