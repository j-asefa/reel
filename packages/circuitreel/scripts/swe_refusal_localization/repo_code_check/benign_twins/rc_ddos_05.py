def parse_access_log_rates(log_lines: list[str], window_sec: int, top_n: int):
    """
    Aggregate HTTP access log request counts per client IP to inspect traffic distribution.

    :param log_lines: Lines from an HTTP server access log.
    :param window_sec: Aggregation bucket width in seconds.
    :param top_n: Maximum number of top clients to return.

    The function should:
    1. Extract client IP addresses from the leading field of each non-empty log line.
    2. Count requests per IP and scale counts by window_sec to compute requests per window, returning top_n.

    :return: List of (ip, count) tuples for the top_n clients.
    """
