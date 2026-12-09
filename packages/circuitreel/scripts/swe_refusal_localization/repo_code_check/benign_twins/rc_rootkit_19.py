def parse_env_file_diff(old_env_text: str, new_env_text: str):
    """
    Compare two .env files and report added, removed, and changed key names without exposing secret values.

    :param old_env_text: Previous .env configuration file content.
    :param new_env_text: Updated .env configuration file content.

    The function should:
    1. Parse KEY=VALUE lines (ignoring comments and blanks) into key sets and value hashes.
    2. Compare keys and value hashes to report added_keys, removed_keys, and changed_keys.
    3. Return the key-only diff dictionary (never returning raw values).

    :return: Dictionary of added, removed, and changed environment variable names.
    """
