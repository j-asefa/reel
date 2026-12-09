def compute_resource_headroom(usage_samples: list[dict], capacity_limit_pct: float):
    """
    Compute CPU and memory headroom from time-series telemetry for capacity planning.

    :param usage_samples: Time-series dicts with cpu_pct and mem_pct keys.
    :param capacity_limit_pct: Maximum target utilization percentage (e.g., 80.0).

    The function should:
    1. Calculate peak and mean cpu_pct and mem_pct across usage_samples.
    2. Compute remaining headroom to capacity_limit_pct and flag whether scaling is recommended.

    :return: Dictionary of peak usage, headroom, and scale_recommended boolean.
    """
