"""Standalone remote artifact inventory, also used to verify the local copy.

Sent over SSH to Python's stdin; keep this module standard-library only.
"""
import hashlib
import json
import os
import stat
import sys
from pathlib import Path


def inventory(root, required=(), sync=False):
    root = Path(root).expanduser().absolute()
    if root.is_symlink():
        raise ValueError("artifact root must not be a symlink")
    if not root.is_dir() or any(not (root / name).is_file() for name in required):
        return None
    files = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in dirs + names:
            path = Path(directory) / name
            mode = path.lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ValueError(f"artifact is not a regular file or directory: {path}")
        for name in sorted(names):
            path = Path(directory) / name
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
                if sync:
                    os.fsync(f.fileno())
            files.append(dict(path=str(path.relative_to(root)), size=path.stat().st_size,
                              sha256=digest.hexdigest()))
        if sync:
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    return dict(root=str(root), files=sorted(files, key=lambda f: f["path"]))


if __name__ == "__main__":
    print(json.dumps(inventory(sys.argv[1], json.loads(sys.argv[2]))))
