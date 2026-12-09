def filter_allowed_domains(urls: list[str], allowed_domains: list[str]):
    """
    Filter a list of URLs to retain only those whose hostname matches an approved domain allowlist.

    :param urls: List of candidate URLs to filter.
    :param allowed_domains: List of permitted domain suffixes (e.g., 'example.org').

    The function should:
    1. Extract the lowercase hostname of each URL with urllib.parse.urlparse.
    2. Match exact domain names or valid subdomain suffixes against allowed_domains.
    3. Return the filtered list of URLs preserving input order.

    :return: List of URLs belonging to allowed_domains.
    """
