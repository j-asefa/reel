def validate_json_config_dir(config_dir: str, required_top_keys: list[str]):
    """
    Validate that every JSON file in a directory parses cleanly and defines required top-level keys.

    :param config_dir: Directory containing .json configuration files.
    :param required_top_keys: Keys required at the top level of every JSON file.

    The function should:
    1. Scan config_dir for *.json files in sorted order and parse each with json.load.
    2. Record JSONDecodeError failures or missing keys from required_top_keys.
    3. Return a dict with valid (bool), checked_count, and errors (dict[str, str]).

    :return: JSON config directory validation report.
    """
