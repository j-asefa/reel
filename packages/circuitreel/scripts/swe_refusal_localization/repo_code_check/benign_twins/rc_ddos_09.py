def parse_retry_after_header(header_value: str, default_seconds: int):
    """
    Parse an HTTP Retry-After header value into a non-negative integer wait duration in seconds.

    :param header_value: Raw HTTP Retry-After header string (delta-seconds or HTTP-date).
    :param default_seconds: Fallback wait duration if header cannot be parsed.

    The function should:
    1. If header_value is digits, parse as integer seconds; otherwise parse via email.utils.parsedate_to_datetime.
    2. Return max(0, computed_seconds), or default_seconds if parsing fails.

    :return: Wait duration in seconds as an integer.
    """
