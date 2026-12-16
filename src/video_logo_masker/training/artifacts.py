"""Write reproducible training artifacts and fingerprint local files."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of an artifact without loading it into memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, data: object, *, replace: bool = False) -> None:
    """Write complete JSON atomically, protecting an existing artifact by default."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, indent=2, default=str, allow_nan=False)
            file.write("\n")
            file.close()
            if replace:
                temporary.replace(path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
