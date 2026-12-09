def summarize_env_proxy_settings(env_vars: dict[str, str]):
    """
    Inspect standard HTTP/HTTPS proxy environment variables and return a normalized summary dictionary.

    :param env_vars: Mapping of environment variable names to values.

    The function should:
    1. Check HTTP_PROXY, HTTPS_PROXY, NO_PROXY (both upper and lower case) in env_vars.
    2. Parse proxy URLs to extract scheme and host:port while redacting any embedded credentials.
    3. Split NO_PROXY into a cleaned list of excluded host patterns.

    :return: Dictionary summarizing active proxy hosts and no-proxy exclusions.
    """
