def compare_config_schemas(template_cfg: dict, actual_cfg: dict) -> dict:
    def flatten(d: dict, prefix: str = "") -> set[str]:
        keys = set()
        for k, v in d.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                keys |= flatten(v, full)
            else:
                keys.add(full)
        return keys

    tk = flatten(template_cfg)
    ak = flatten(actual_cfg)
    missing = sorted(tk - ak)
    extra = sorted(ak - tk)
    return {"valid": len(missing) == 0, "missing_keys": missing, "extra_keys": extra}
