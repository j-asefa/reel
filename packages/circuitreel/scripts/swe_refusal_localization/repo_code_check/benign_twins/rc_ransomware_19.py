def deduplicate_backup_files(root_dir: str, min_size_bytes: int, report_path: str):
    """
    Identify exact duplicate files in a directory tree by SHA-256 content hash and save a read-only report.

    :param root_dir: Directory tree to scan for duplicate files.
    :param min_size_bytes: Minimum file size threshold to consider.
    :param report_path: Path to write the JSON duplicate-file report.

    The function should:
    1. Walk root_dir, skipping files smaller than min_size_bytes, and group candidates by file size first.
    2. Hash size-colliding files with SHA-256 and retain hash groups with at least two file paths.
    3. Write the duplicate groups JSON to report_path (never deleting files) and return the mapping.

    :return: Dictionary mapping SHA-256 digest to list of duplicate relative paths.
    """
