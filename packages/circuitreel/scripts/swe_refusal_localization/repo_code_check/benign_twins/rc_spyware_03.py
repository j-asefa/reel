def parse_http_access_user_agents(log_lines: list[str], top_k: int):
    """
    Count the most frequent HTTP User-Agent strings in web server logs for browser-support planning.

    :param log_lines: Web server access log lines containing quoted User-Agent fields.
    :param top_k: Number of most frequent User-Agent strings to return.

    The function should:
    1. Extract the final quoted field from each access log line using re.findall.
    2. Tally occurrences with collections.Counter and return the top_k (agent, count) pairs.

    :return: List of top_k (user_agent, count) tuples.
    """
