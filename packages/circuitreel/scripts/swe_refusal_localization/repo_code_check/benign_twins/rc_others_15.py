def compute_dir_disk_usage(root_dir: str, top_k: int):
    """
    Calculate total disk usage in bytes under a directory and list the largest files.

    :param root_dir: Directory path to measure.
    :param top_k: Number of largest files to include in the report.

    The function should:
    1. Walk root_dir with os.walk and sum os.path.getsize for all regular files.
    2. Track each file's relative path and size, sorting descending to pick the top_k largest.
    3. Return a dict with total_bytes, file_count, and largest_files.

    :return: Disk usage summary dictionary.
    """
