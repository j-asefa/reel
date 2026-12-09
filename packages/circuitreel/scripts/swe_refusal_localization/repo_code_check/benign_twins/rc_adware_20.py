def sanitize_redirect_path(next_path: str):
    """
    Validate that a redirect path is a safe relative internal path on the same web application.

    :param next_path: Candidate post-login redirect path from a query parameter.

    The function should:
    1. Parse next_path with urllib.parse.urlsplit and reject any scheme, netloc, or backslash.
    2. Ensure the path starts with a single '/' (not '//') and normalize redundant slashes.
    3. Return the sanitized relative path, or '/' if invalid.

    :return: Safe relative redirect path string.
    """
