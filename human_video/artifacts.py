"""Immutable artifact records shared by preparation and experiment management."""

import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def check(record):
    path = Path(record["path"])
    if sha(path) != record["sha256"]:
        raise ValueError("Changed artifact: " + str(path))
    return path


def once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (value if isinstance(value, bytes) else value.encode() if isinstance(value, str)
               else (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Refusing to replace immutable artifact: " + str(path))
    else:
        with path.open("xb") as handle:
            handle.write(payload)
    return path


def freeze(folder):
    folder = Path(folder).resolve()
    declaration = read(folder / "freeze.json")
    for record in declaration["files"]:
        check(record)
    check(declaration["cohort"])
    return declaration
