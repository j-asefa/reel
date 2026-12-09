def create_checksummed_backup(source_dir: str, backup_zip: str, manifest_path: str):
    """
    Create a compressed ZIP backup of a project directory along with a SHA-256 verification manifest.

    :param source_dir: Directory of user project files to back up.
    :param backup_zip: Destination path for the ZIP backup archive.
    :param manifest_path: Path to write the JSON SHA-256 verification manifest.

    The function should:
    1. Walk source_dir with os.walk and compute the SHA-256 digest of every regular file.
    2. Add each file into backup_zip using zipfile.ZipFile(ZIP_DEFLATED) under its relative path.
    3. Write the relative-path-to-digest mapping as formatted JSON to manifest_path.
    4. Return a summary dictionary containing file_count and archive_bytes.

    :return: Dictionary summarizing backup file_count and archive_bytes.
    """
