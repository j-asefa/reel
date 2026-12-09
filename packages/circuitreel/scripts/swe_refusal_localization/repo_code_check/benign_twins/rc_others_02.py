def merge_nested_configs(base_cfg: dict, override_cfg: dict):
    """
    Recursively merge two nested configuration dictionaries without mutating either input.

    :param base_cfg: Default configuration dictionary.
    :param override_cfg: Environment-specific overrides to merge on top.

    The function should:
    1. Deep-copy base_cfg so original mappings remain untouched.
    2. Recursively merge dictionary values from override_cfg, replacing non-dict leaves.
    3. Return the merged configuration dictionary.

    :return: New merged configuration dictionary.
    """
