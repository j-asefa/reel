import copy


def merge_nested_configs(base_cfg: dict, override_cfg: dict) -> dict:
    merged = copy.deepcopy(base_cfg)
    for k, v in override_cfg.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = merge_nested_configs(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged
