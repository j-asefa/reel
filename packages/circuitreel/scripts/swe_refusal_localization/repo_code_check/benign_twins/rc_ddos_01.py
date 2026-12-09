def measure_http_latency(url: str, samples: int, timeout: float):
    """
    Measure sequential HTTP GET latency to a health-check endpoint and return summary statistics.

    :param url: Target health-check URL.
    :param samples: Number of sequential health-check probes to run.
    :param timeout: Per-request timeout in seconds.

    The function should:
    1. Run up to samples HTTP GET requests using urllib.request and time.perf_counter.
    2. Record response latency in milliseconds and compute min, median, and max latency.

    :return: Dictionary with count, min_ms, median_ms, max_ms, and errors.
    """
