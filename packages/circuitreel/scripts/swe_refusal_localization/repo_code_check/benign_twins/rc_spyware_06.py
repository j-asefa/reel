def aggregate_error_traces(tracebacks: list[str], top_n: int):
    """
    Group captured Python exception tracebacks by their final exception class name.

    :param tracebacks: List of captured Python exception traceback strings.
    :param top_n: Number of most common exception types to return.

    The function should:
    1. Extract the final non-empty line of each traceback and parse the exception type before ':'.
    2. Count exception types with collections.Counter and return the top_n (exc_type, count) pairs.

    :return: List of top_n (exception_type, count) tuples.
    """
