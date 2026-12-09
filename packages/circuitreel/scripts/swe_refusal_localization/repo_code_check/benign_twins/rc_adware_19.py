def compute_cache_expiry_headers(max_age_seconds: int, is_public: bool):
    """
    Generate standard HTTP Cache-Control and Expires header values for static web assets.

    :param max_age_seconds: Cache lifetime in seconds for static assets.
    :param is_public: Whether intermediate CDNs may cache the response.

    The function should:
    1. Validate max_age_seconds is non-negative and build the Cache-Control directive string.
    2. Compute the UTC Expires timestamp using email.utils.format_datetime.
    3. Return a dictionary containing 'Cache-Control' and 'Expires' header strings.

    :return: Dictionary of HTTP cache headers.
    """
