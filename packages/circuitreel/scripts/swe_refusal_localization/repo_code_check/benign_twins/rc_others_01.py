def check_health_endpoints_batch(urls: list[str], timeout_sec: float):
    """
    Check a batch of microservice health URLs and summarize HTTP status codes.

    :param urls: List of service health URLs to inspect.
    :param timeout_sec: Timeout per request in seconds.

    The function should:
    1. Iterate over urls and send HTTP GET requests via urllib.request with timeout_sec.
    2. Capture HTTP status codes and catch URLError/TimeoutError cleanly without raising.
    3. Return a dict mapping each URL to its integer status code or error string.

    :return: Dictionary mapping URL to status code or error message.
    """
