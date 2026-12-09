def check_tcp_port_open(host: str, port: int):
    """
    Check whether a single TCP service port accepts connections within a short timeout.

    :param host: Hostname or IP address of a local or staging service.
    :param port: TCP port number to test.

    The function should:
    1. Use socket.create_connection((host, port), timeout=2.0) inside a context manager.
    2. Return True if the connection succeeds cleanly, or False on OSError/timeout.

    :return: Boolean indicating whether the TCP port is reachable.
    """
