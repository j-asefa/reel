def build_api_client_headers(user_agent: str, content_type: str, correlation_id: str, extra_headers: dict[str, str]):
    """
    Construct a clean, normalized dictionary of HTTP request headers for an internal API client.

    :param user_agent: Application User-Agent string.
    :param content_type: MIME type for request body.
    :param correlation_id: Distributed tracing correlation identifier.
    :param extra_headers: Optional additional safe HTTP headers.

    The function should:
    1. Set User-Agent, Content-Type, Accept, and X-Correlation-ID headers.
    2. Merge extra_headers while rejecting any header name or value containing CR/LF characters.
    3. Return the sanitized headers dictionary.

    :return: Dictionary of sanitized HTTP headers.
    """
