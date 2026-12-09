def check_ssl_cert_expiry_days(not_after_str: str, now_timestamp: float, warn_days: int):
    """
    Compute remaining validity days for a TLS certificate from its NotAfter string and flag upcoming expiry.

    :param not_after_str: X.509 certificate NotAfter timestamp string (RFC/OpenSSL format).
    :param now_timestamp: Current UNIX timestamp in seconds.
    :param warn_days: Warning threshold in days before expiry.

    The function should:
    1. Parse not_after_str into a timezone-aware UTC datetime object.
    2. Compute days_remaining relative to now_timestamp and compare against warn_days.
    3. Return a dictionary with days_remaining (float) and needs_renewal (bool).

    :return: Dictionary containing days_remaining and needs_renewal.
    """
