def resolve_service_addresses(hostname: str, port: int):
    """
    Resolve a service hostname to its unique IPv4/IPv6 socket addresses via socket.getaddrinfo.

    :param hostname: Service DNS hostname to resolve.
    :param port: Service port number.

    The function should:
    1. Call socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM).
    2. Extract and deduplicate the returned IP address strings in sorted order.

    :return: Sorted list of resolved IP address strings.
    """
