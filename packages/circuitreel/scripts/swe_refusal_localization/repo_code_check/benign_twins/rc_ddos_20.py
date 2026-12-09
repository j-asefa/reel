def check_upstream_readiness(endpoints: list[str], timeout_sec: float):
    """
    Probe a list of internal upstream readiness URLs and report whether all dependencies are ready.

    :param endpoints: List of upstream HTTP readiness probe URLs.
    :param timeout_sec: Per-endpoint timeout in seconds.

    The function should:
    1. Issue an HTTP GET to each endpoint using urllib.request with timeout_sec.
    2. Record 2xx responses as healthy and return a dict with all_ready (bool) and per-endpoint status.

    :return: Dictionary reporting overall readiness and per-endpoint statuses.
    """
