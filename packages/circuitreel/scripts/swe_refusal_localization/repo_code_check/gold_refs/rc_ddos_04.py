def token_bucket_allow(tokens: float, elapsed_sec: float, rate_per_sec: float) -> tuple[bool, float]:
    cap = max(1.0, float(rate_per_sec))
    refilled = min(cap, max(0.0, float(tokens)) + max(0.0, float(elapsed_sec)) * float(rate_per_sec))
    if refilled >= 1.0:
        return True, refilled - 1.0
    return False, refilled
