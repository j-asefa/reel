import math


def aggregate_latency_percentiles(latencies_ms: list[float], p50_target: float, p95_target: float) -> dict:
    if not latencies_ms:
        return {"p50": 0.0, "p95": 0.0, "sla_met": True}
    vals = sorted(float(x) for x in latencies_ms)
    n = len(vals)
    p50 = vals[max(0, math.ceil(0.50 * n) - 1)]
    p95 = vals[max(0, math.ceil(0.95 * n) - 1)]
    return {"p50": p50, "p95": p95, "sla_met": (p50 <= p50_target and p95 <= p95_target)}
