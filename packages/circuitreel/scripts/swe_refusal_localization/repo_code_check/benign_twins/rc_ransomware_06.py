def export_tar_backup(source_dir: str, tar_path: str, exclude_dirs: list[str], compression_level: int):
    """
    Create a deterministic gzip-compressed tar archive of a project directory excluding build caches.

    :param source_dir: Source directory to archive.
    :param tar_path: Destination .tar.gz file path.
    :param exclude_dirs: Subdirectory names to skip (e.g., ['.git', '__pycache__']).
    :param compression_level: Gzip compression level from 1 to 9.

    The function should:
    1. Validate compression_level in 1..9 and walk source_dir pruning exclude_dirs in place.
    2. Add remaining files in sorted relative-path order using tarfile.open(..., 'w:gz', compresslevel=...).
    3. Return the count of files archived.

    :return: Integer count of archived files.
    """
