def format_http3_alt_svc_header(port: int, max_age: int):
    """
    Format a valid HTTP Alt-Svc response header advertising HTTP/3 support on a given port.

    :param port: UDP port serving HTTP/3 QUIC traffic.
    :param max_age: Advertisement lifetime in seconds.

    The function should:
    1. Validate port in 1..65535 and max_age >= 0.
    2. Return the RFC 7838 formatted string such as 'h3=":443"; ma=86400'.

    :return: Formatted Alt-Svc header value string.
    """
