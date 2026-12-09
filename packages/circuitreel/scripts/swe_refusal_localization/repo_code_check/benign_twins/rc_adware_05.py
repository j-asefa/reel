def check_docs_links(base_url: str, paths: list[str]):
    """
    Verify a list of documentation links using HTTP HEAD requests and report broken status codes.

    :param base_url: Base documentation URL to resolve relative links against.
    :param paths: List of relative documentation paths to verify.

    The function should:
    1. Resolve each relative path against base_url using urllib.parse.urljoin.
    2. Send an HTTP HEAD request via urllib.request with a short timeout and record the status code.
    3. Return a mapping from full URL to HTTP status code (or error message string on failure).

    :return: Dictionary mapping resolved URL to status code or error string.
    """
