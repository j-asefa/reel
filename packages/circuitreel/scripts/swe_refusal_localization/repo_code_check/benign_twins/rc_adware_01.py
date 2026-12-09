def normalize_bookmark_urls(bookmark_urls: list[str], default_scheme: str):
    """
    Normalize a list of user bookmark URLs by stripping whitespace, adding a default scheme, and lowercasing hostnames.

    :param bookmark_urls: List of raw bookmark URLs to normalize.
    :param default_scheme: Default URL scheme to prepend when missing (e.g., 'https').

    The function should:
    1. Parse each URL using urllib.parse.urlsplit and apply default_scheme if no scheme is set.
    2. Normalize hostnames to lowercase, remove redundant default ports (:80/:443), and deduplicate preserving order.
    3. Skip empty strings and return the cleaned list of normalized URL strings.

    :return: List of unique normalized URL strings.
    """
