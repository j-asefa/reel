import hashlib
import json
import os
import zipfile


def create_checksummed_backup(source_dir: str, backup_zip: str, manifest_path: str) -> dict:
    manifest = {}
    with zipfile.ZipFile(backup_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(source_dir):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, source_dir).replace(os.sep, "/")
                data = open(full, "rb").read()
                manifest[rel] = hashlib.sha256(data).hexdigest()
                zf.writestr(rel, data)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return {"file_count": len(manifest), "archive_bytes": os.path.getsize(backup_zip)}
