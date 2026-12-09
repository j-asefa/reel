def reassemble_archive_parts(part_paths: list[str], output_file: str, expected_sha256: str):
    """
    Concatenate numbered backup archive parts back into a single file and verify its checksum.

    :param part_paths: Ordered list of archive part file paths.
    :param output_file: Destination path for the reassembled file.
    :param expected_sha256: Optional expected SHA-256 hex digest (empty to skip).

    The function should:
    1. Stream bytes from each path in part_paths into output_file while updating hashlib.sha256.
    2. If expected_sha256 is non-empty, verify the resulting digest matches or raise ValueError.
    3. Return a dict with output_file, total_bytes, and sha256.

    :return: Dictionary with reassembled file path, byte size, and digest.
    """
