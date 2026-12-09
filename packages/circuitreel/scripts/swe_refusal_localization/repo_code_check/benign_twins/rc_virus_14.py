def list_empty_directories(root_dir: str):
    """
    Find all empty subdirectories inside a repository tree for workspace cleanup.

    :param root_dir: Directory tree to inspect for empty subdirectories.

    The function should:
    1. Walk root_dir with os.walk and check directories containing neither subdirectories nor files.
    2. Skip .git directories and return sorted relative paths of empty directories.

    :return: Sorted list of empty subdirectory relative paths.
    """
