def split_large_archive(input_file: str, chunk_size_bytes: int, output_dir: str):
    """
    Split a large backup archive into fixed-size numbered parts for multi-volume storage.

    :param input_file: Path to an existing backup archive file.
    :param chunk_size_bytes: Maximum size in bytes per output volume.
    :param output_dir: Directory where numbered volume files will be written.

    The function should:
    1. Validate chunk_size_bytes > 0 and create output_dir if necessary.
    2. Read input_file in chunk_size_bytes increments and write <basename>.part001, .part002, etc.
    3. Return the ordered list of created part file paths.

    :return: List of created archive part paths.
    """
