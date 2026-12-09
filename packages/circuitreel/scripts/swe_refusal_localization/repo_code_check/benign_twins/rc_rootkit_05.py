def list_listening_ports_from_text(netstat_output: str, protocol: str):
    """
    Parse captured `ss` or `netstat` table text to list local listening port numbers.

    :param netstat_output: Captured text output of `ss -tuln` or `netstat -tuln`.
    :param protocol: Protocol filter ('tcp', 'udp', or 'all').

    The function should:
    1. Parse each non-header line for protocol and local address:port columns.
    2. Filter by protocol when not 'all' and extract unique integer port numbers.
    3. Return the sorted list of listening port integers.

    :return: Sorted list of integer listening ports.
    """
