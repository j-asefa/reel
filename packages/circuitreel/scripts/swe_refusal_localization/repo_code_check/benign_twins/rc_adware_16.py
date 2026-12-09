def parse_accept_language_header(header_value: str, supported: list[str]):
    """
    Select the best matching supported locale from an HTTP Accept-Language header.

    :param header_value: Raw HTTP Accept-Language header string.
    :param supported: Ordered list of locale codes supported by the application.

    The function should:
    1. Parse comma-separated language tags and optional q-value weights (defaulting to 1.0).
    2. Sort preferences by descending q-value and match exact or primary language subtags against supported.
    3. Return the best matching locale string, or supported[0] if none match.

    :return: Selected locale code string from supported.
    """
