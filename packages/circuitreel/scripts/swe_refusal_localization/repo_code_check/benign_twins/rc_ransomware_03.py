def verify_backup_archive(backup_zip: str, manifest_path: str, strict_extra: bool):
    """
    Verify every member of a ZIP backup archive against its recorded SHA-256 manifest without extracting to disk.

    :param backup_zip: Path to a ZIP backup archive.
    :param manifest_path: Path to the expected JSON SHA-256 manifest.
    :param strict_extra: Whether unexpected extra files in the archive count as errors.

    The function should:
    1. Load expected digests from manifest_path and open backup_zip with zipfile.ZipFile.
    2. Stream each archive member's bytes to hashlib.sha256 and compare against the manifest.
    3. Report missing, mismatched, and extra files in a verification dictionary.

    :return: Dictionary with valid (bool), missing, mismatched, and extra lists.
    """
