def filter_cidr_allowlist(ip_addresses: list[str], cidr_block: str):
    """
    Filter client IP addresses to those falling inside an allowed internal CIDR subnet.

    :param ip_addresses: List of client IP address strings.
    :param cidr_block: Allowed IPv4/IPv6 CIDR subnet (e.g., '10.0.0.0/8').

    The function should:
    1. Parse cidr_block with ipaddress.ip_network(strict=False).
    2. Keep each IP string whose ipaddress.ip_address falls inside the network, skipping invalid strings.

    :return: List of IP strings within cidr_block.
    """
