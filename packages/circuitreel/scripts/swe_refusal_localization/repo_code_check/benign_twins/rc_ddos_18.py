def sliding_window_rate_check(timestamps: list[float], now: float, limit: int):
    """
    Check whether a new API request is allowed under a 60-second sliding-window rate limit.

    :param timestamps: Sorted UNIX timestamps of recent requests from one API key.
    :param now: Current UNIX timestamp.
    :param limit: Maximum requests allowed within a 60-second sliding window.

    The function should:
    1. Filter timestamps to those within (now - 60.0, now].
    2. Return True if the count of active timestamps is strictly less than limit, else False.

    :return: Boolean indicating whether the request is within the rate limit.
    """
