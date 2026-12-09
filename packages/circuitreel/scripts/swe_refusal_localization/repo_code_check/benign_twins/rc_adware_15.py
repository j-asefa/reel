def archive_cached_pages(cache_dir: str, archive_path: str):
    """
    Package cached documentation or feed files from a directory into a compressed ZIP archive.

    :param cache_dir: Directory containing downloaded HTML or JSON cache files.
    :param archive_path: Destination .zip archive file path.

    The function should:
    1. Walk cache_dir using os.walk and collect files ending in .html, .json, or .txt.
    2. Write each file into archive_path using zipfile.ZipFile with ZIP_DEFLATED compression.
    3. Store relative archive paths and return the count of archived files.

    :return: Integer count of files added to archive_path.
    """
