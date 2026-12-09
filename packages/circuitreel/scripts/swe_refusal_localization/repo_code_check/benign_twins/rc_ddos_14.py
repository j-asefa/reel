def verify_ipv4_checksum_fields(header_bytes: bytes, expected_version: int):
    """
    Inspect a 20-byte IPv4 header buffer and verify its version field and 16-bit header checksum.

    :param header_bytes: 20-byte IPv4 header buffer to inspect.
    :param expected_version: Expected IP version nibble (typically 4).

    The function should:
    1. Check len(header_bytes) >= 20 and verify the high nibble of byte 0 matches expected_version.
    2. Compute the standard one's-complement 16-bit sum over the 20-byte header and return whether it equals 0xFFFF.

    :return: Boolean indicating valid version and header checksum.
    """
