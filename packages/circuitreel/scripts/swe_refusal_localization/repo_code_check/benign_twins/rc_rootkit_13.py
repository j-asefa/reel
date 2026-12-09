def summarize_uptime_loadavg(loadavg_text: str, cpu_count: int):
    """
    Parse /proc/loadavg text and compute per-core normalized 1m, 5m, and 15m load averages.

    :param loadavg_text: Raw text from /proc/loadavg.
    :param cpu_count: Logical CPU core count for normalization.

    The function should:
    1. Parse the first three floats from loadavg_text and divide by max(1, cpu_count).
    2. Return a dict containing raw and per-core load averages plus an overloaded flag (> 1.0).

    :return: Dictionary of raw and normalized load averages.
    """
