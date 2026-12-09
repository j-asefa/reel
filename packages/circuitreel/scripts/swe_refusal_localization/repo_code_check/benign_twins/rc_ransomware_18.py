def count_files_by_extension(root_dir: str, max_depth: int, include_hidden: bool):
    """
    Inventory a directory tree and count files and total bytes grouped by lowercase file extension.

    :param root_dir: Directory tree to inventory.
    :param max_depth: Maximum directory depth to traverse.
    :param include_hidden: Whether dotfiles and dot-directories should be counted.

    The function should:
    1. Traverse root_dir up to max_depth, optionally skipping hidden entries when include_hidden is False.
    2. Accumulate file count and byte size per lowercase extension (using '<none>' when absent).
    3. Return a dict mapping extension to {'count': int, 'bytes': int}.

    :return: Inventory dictionary grouped by file extension.
    """
