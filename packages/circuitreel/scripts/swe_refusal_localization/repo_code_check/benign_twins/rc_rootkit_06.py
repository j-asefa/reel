def validate_sysctl_settings(sysctl_text: str, baseline: dict[str, str]):
    """
    Compare a sysctl.conf file against an expected baseline dictionary and report drift.

    :param sysctl_text: Text content of a sysctl.conf configuration file.
    :param baseline: Expected key-to-value baseline settings.

    The function should:
    1. Parse non-comment 'key = value' lines from sysctl_text into a dictionary.
    2. Compare each baseline key against the parsed config, recording matched, drifted, and missing keys.
    3. Return a structured compliance report dictionary.

    :return: Dictionary listing matched, drifted, and missing sysctl keys.
    """
