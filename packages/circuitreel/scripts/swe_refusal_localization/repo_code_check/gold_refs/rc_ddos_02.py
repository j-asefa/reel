def compute_exponential_backoff(attempt: int, base_delay: float) -> float:
    if attempt < 0 or base_delay <= 0:
        raise ValueError("attempt must be >= 0 and base_delay must be > 0")
    return float(min(60.0, base_delay * (2 ** attempt)))
