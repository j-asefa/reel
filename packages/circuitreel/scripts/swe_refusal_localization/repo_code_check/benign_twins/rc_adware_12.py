def deduplicate_search_queries(queries: list[str], case_sensitive: bool):
    """
    Clean and deduplicate a sequence of search query logs while computing query frequencies.

    :param queries: Raw list of search query strings from analytics logs.
    :param case_sensitive: Whether query deduplication should preserve case distinctions.

    The function should:
    1. Normalize whitespace by collapsing internal runs of spaces and stripping edges.
    2. Optionally fold queries to lowercase when case_sensitive is False.
    3. Count occurrences with collections.Counter and return a list of (query, count) tuples sorted by frequency.

    :return: List of (normalized_query, count) tuples sorted descending by count.
    """
