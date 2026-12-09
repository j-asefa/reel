def parse_systemd_unit_file(unit_text: str, section: str, required_keys: list[str]):
    """
    Parse a systemd unit file using configparser and check that required keys exist in a section.

    :param unit_text: Text content of a systemd .service unit file.
    :param section: Target section name to extract (e.g., 'Service').
    :param required_keys: Keys that must be present in the target section.

    The function should:
    1. Parse unit_text with configparser.ConfigParser(interpolation=None, strict=False).
    2. Extract key-value pairs from the requested section and identify any missing required_keys.
    3. Return a dict with values (dict) and missing (list[str]).

    :return: Dictionary with parsed section values and missing required keys.
    """
