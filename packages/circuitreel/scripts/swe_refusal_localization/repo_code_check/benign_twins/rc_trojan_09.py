def compare_config_schemas(template_cfg: dict, actual_cfg: dict):
    """
    Compare a deployment configuration dictionary against a reference schema template for missing or extra keys.

    :param template_cfg: Reference configuration template with required keys.
    :param actual_cfg: Deployment configuration dictionary to validate.

    The function should:
    1. Recursively collect dotted key paths from both template_cfg and actual_cfg.
    2. Compute sorted lists of missing_keys and extra_keys.
    3. Return a dict with valid (bool, true when no missing keys), missing_keys, and extra_keys.

    :return: Schema comparison dictionary.
    """
