def build_utm_tracking_url(base_url: str, params: dict[str, str]):
    """
    Append or update query parameters on a URL cleanly while preserving existing query keys and fragments.

    :param base_url: Destination documentation or campaign page URL.
    :param params: Dictionary of query parameters to merge into the URL.

    The function should:
    1. Split base_url using urllib.parse.urlsplit and parse existing query parameters with parse_qsl.
    2. Merge params into the query mapping, sorting keys deterministically.
    3. Reassemble the URL with urllib.parse.urlunsplit and return it.

    :return: Updated URL string with merged query parameters.
    """
