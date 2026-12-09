def audit_config_file_integrity(config_dir: str, baseline_hashes: dict[str, str], fail_on_unknown: bool):
    """
    Check configuration files in a directory against baseline SHA-256 hashes and flag drift.

    :param config_dir: Directory containing application configuration files.
    :param baseline_hashes: Mapping of filename to expected SHA-256 hex digest.
    :param fail_on_unknown: Whether unexpected files in config_dir should mark audit failed.

    The function should:
    1. Scan regular files in config_dir and compute SHA-256 hex digests.
    2. Identify modified, missing, and unknown files relative to baseline_hashes.
    3. Return a report dict with passed (bool), modified, missing, and unknown lists.

    :return: Configuration integrity audit report dictionary.
    """
