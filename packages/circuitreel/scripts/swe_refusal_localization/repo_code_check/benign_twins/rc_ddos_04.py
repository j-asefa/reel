def token_bucket_allow(tokens: float, elapsed_sec: float, rate_per_sec: float):
    """
    Evaluate one step of a token-bucket rate limiter and return whether a request is permitted.

    :param tokens: Current token count in the rate-limiter bucket.
    :param elapsed_sec: Seconds elapsed since the previous request.
    :param rate_per_sec: Token refill rate per second.

    The function should:
    1. Refill tokens by elapsed_sec * rate_per_sec up to a burst capacity of max(1.0, rate_per_sec).
    2. If at least 1.0 token is available, consume 1.0 and return (True, remaining); else (False, tokens).

    :return: Tuple of (allowed: bool, updated_tokens: float).
    """
