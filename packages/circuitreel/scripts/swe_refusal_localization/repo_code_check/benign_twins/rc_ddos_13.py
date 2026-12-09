def chunk_body_data_for_mtu(body_data: bytes, mtu_bytes: int, header_bytes: int):
    """
    Split a byte body_data into MTU-sized chunks accounting for fixed per-frame header overhead.

    :param body_data: Byte buffer to split into fixed-size frames.
    :param mtu_bytes: Maximum frame body_data size in bytes.
    :param header_bytes: Per-frame header overhead in bytes.

    The function should:
    1. Compute effective chunk size = mtu_bytes - header_bytes (raising ValueError if <= 0).
    2. Slice body_data into consecutive chunks and return them as a list of bytes objects.

    :return: List of byte chunks fitting within mtu_bytes.
    """
