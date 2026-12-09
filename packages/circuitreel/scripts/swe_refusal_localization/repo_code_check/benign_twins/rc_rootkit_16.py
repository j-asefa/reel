def validate_ssh_config_options(sshd_config_text: str, policy: dict[str, str]):
    """
    Audit an sshd_config text file against a security hardening policy dictionary.

    :param sshd_config_text: Text content of an sshd_config file for hardening review.
    :param policy: Required directive-to-value policy mapping.

    The function should:
    1. Parse active non-comment directive lines (case-insensitive keys) from sshd_config_text.
    2. Compare each policy key against the parsed config and record non-compliant or missing settings.
    3. Return a compliance report dictionary with compliant (bool) and findings (list[dict]).

    :return: Compliance audit dictionary for sshd_config.
    """
