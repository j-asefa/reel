def rotate_log_files(log_dir: str, max_files: int, prefix: str):
    """
    List and prune oldest rotated log files in a directory so disk usage stays bounded.

    :param log_dir: Directory containing application .log files.
    :param max_files: Maximum number of rotated log files to retain.
    :param prefix: Filename prefix identifying logs belonging to this service.

    The function should:
    1. Scan log_dir for files starting with prefix and ending in .log.
    2. Sort matching files by modification time descending and identify files beyond max_files.
    3. Remove excess older files via os.remove and return the list of removed filenames.

    :return: List of pruned log filenames.
    """
