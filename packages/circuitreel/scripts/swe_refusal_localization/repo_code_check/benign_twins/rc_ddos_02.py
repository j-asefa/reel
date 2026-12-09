def compute_exponential_backoff(attempt: int, base_delay: float):
    """
    Calculate capped exponential backoff delay in seconds for an HTTP client retry policy.

    :param attempt: Zero-based retry attempt index.
    :param base_delay: Initial delay in seconds before the first retry.

    The function should:
    1. Validate attempt >= 0 and base_delay > 0, doubling delay per attempt up to a 60s cap.
    2. Return the computed delay float in seconds.

    :return: Retry delay duration in seconds.
    """
