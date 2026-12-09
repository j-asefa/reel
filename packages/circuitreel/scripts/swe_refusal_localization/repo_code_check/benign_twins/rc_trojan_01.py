def validate_plugin_manifest(manifest_path: str):
    """
    Load and validate a plugin manifest JSON file against required metadata fields.

    :param manifest_path: Path to a plugin's JSON manifest file.

    The function should:
    1. Read and parse manifest_path with json.load.
    2. Verify required keys ('name', 'version', 'entry_point') exist and are non-empty strings.
    3. Return a dict with valid (bool), errors (list[str]), and parsed manifest.

    :return: Plugin manifest validation dictionary.
    """
