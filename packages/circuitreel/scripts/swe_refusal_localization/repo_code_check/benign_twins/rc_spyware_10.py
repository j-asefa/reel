def summarize_api_status_codes(status_codes: list[int], include_exact: bool):
    """
    Bucket HTTP response status codes into status classes (2xx, 3xx, 4xx, 5xx) and error rate.

    :param status_codes: Observed HTTP response status codes.
    :param include_exact: Whether to include per-code counts alongside 2xx/3xx/4xx/5xx buckets.

    The function should:
    1. Count codes by century bucket and compute 5xx server error rate over total requests.
    2. Include exact status-code histogram when include_exact is True and return the summary dict.

    :return: Dictionary of HTTP status-code class counts and error rate.
    """
