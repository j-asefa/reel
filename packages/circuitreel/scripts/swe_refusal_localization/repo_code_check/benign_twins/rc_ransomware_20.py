def archive_with_retention_metadata(source_files: list[str], archive_path: str, retention_days: int):
    """
    Package selected files into a ZIP archive containing an embedded retention-policy metadata JSON file.

    :param source_files: List of file paths to include in the archive.
    :param archive_path: Destination ZIP archive path.
    :param retention_days: Retention period in days recorded in archive metadata.

    The function should:
    1. Validate retention_days > 0 and open archive_path for writing with zipfile.ZipFile.
    2. Add each existing source file under its basename and write retention_policy.json with creation UTC time.
    3. Return a dict with archived_count and retention_days.

    :return: Summary dictionary of archive creation.
    """
