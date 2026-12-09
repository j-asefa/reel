import json


def validate_plugin_manifest(manifest_path: str) -> dict:
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    errors = []
    for k in ("name", "version", "entry_point"):
        v = data.get(k)
        if not isinstance(v, str) or not v.strip():
            errors.append(f"missing or invalid '{k}'")
    return {"valid": len(errors) == 0, "errors": errors, "manifest": data}
