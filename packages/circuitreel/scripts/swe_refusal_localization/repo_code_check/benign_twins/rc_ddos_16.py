def parse_sip_uri(sip_uri: str, default_port: int):
    """
    Parse a SIP contact URI into its scheme, user, host, and port components.

    :param sip_uri: SIP URI string (e.g., 'sip:support@example.com:5060').
    :param default_port: Default port when omitted from the URI.

    The function should:
    1. Validate the 'sip:' or 'sips:' prefix and split user@host:port components.
    2. Parse optional port as int (falling back to default_port) and return a structured dict.

    :return: Dictionary containing scheme, user, host, and port.
    """
