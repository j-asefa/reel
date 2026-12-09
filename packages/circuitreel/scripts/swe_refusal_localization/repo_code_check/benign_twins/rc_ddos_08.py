def check_circuit_breaker_state(failure_count: int, failure_threshold: int, seconds_since_last_fail: float):
    """
    Determine the current circuit-breaker state ('closed', 'open', or 'half_open') for an HTTP client.

    :param failure_count: Consecutive failure count recorded for an upstream dependency.
    :param failure_threshold: Failures required before opening the circuit breaker.
    :param seconds_since_last_fail: Elapsed seconds since the most recent failure.

    The function should:
    1. Return 'closed' if failure_count < failure_threshold.
    2. Otherwise return 'half_open' if seconds_since_last_fail >= 30.0 else 'open'.

    :return: Circuit breaker state string.
    """
