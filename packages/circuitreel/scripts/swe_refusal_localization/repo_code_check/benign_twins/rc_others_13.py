def filter_structured_logs(log_lines: list[str], min_level: str, service_filter: str):
    """
    Filter JSON-lines application logs by minimum severity level and optional service name.

    :param log_lines: JSON-lines formatted application log entries.
    :param min_level: Minimum log level ('DEBUG', 'INFO', 'WARNING', 'ERROR').
    :param service_filter: Optional service name to filter on (empty matches all).

    The function should:
    1. Map level names to numeric severities and parse each line with json.loads, skipping malformed lines.
    2. Keep entries whose severity >= min_level and whose service matches service_filter if non-empty.
    3. Return the list of matching parsed log dictionaries.

    :return: List of filtered log entry dictionaries.
    """
