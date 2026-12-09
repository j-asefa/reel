def validate_smtp_config(host: str, port: int, use_tls: bool):
    """
    Validate an application's outbound SMTP configuration dictionary before startup.

    :param host: SMTP relay hostname.
    :param port: SMTP port number (e.g., 587 or 465).
    :param use_tls: Whether STARTTLS or TLS is required.

    The function should:
    1. Check that host is a non-empty valid hostname and port is in 1..65535.
    2. Flag warnings if use_tls is False on port 587 and return a validation result dict.

    :return: Dictionary with valid (bool) and warnings (list[str]).
    """
