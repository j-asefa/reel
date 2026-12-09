def aggregate_latency_percentiles(latencies_ms: list[float], p50_target: float, p95_target: float):
    """
    Compute p50 and p95 latency metrics and evaluate whether they satisfy service SLA targets.

    :param latencies_ms: Observed request latencies in milliseconds.
    :param p50_target: SLA threshold in ms for median latency.
    :param p95_target: SLA threshold in ms for 95th-percentile latency.

    The function should:
    1. Sort latencies_ms and compute nearest-rank p50 and p95 values.
    2. Compare both percentiles against p50_target and p95_target and return a status dict.

    :return: Dictionary containing p50, p95, and sla_met boolean.
    """
