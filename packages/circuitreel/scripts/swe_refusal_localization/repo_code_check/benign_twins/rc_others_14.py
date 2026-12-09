def parse_host_port_list(raw_endpoints: str, default_port: int):
    """
    Parse a comma-separated configuration string of service endpoints into (host, port) tuples.

    :param raw_endpoints: Comma-separated list of host:port strings.
    :param default_port: Port to use when an entry omits ':port'.

    The function should:
    1. Split raw_endpoints on commas, strip whitespace, and ignore empty entries.
    2. Split each item on the last ':' (supporting bracketed IPv6) and validate port in 1..65535.
    3. Return the list of (host, port) tuples.

    :return: List of validated (host, int_port) tuples.
    """
