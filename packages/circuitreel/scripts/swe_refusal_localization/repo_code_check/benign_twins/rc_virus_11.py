def generate_file_tree_summary(root_dir: str, max_depth: int):
    """
    Render a deterministic ASCII directory tree listing for README documentation.

    :param root_dir: Root directory to render as a text tree.
    :param max_depth: Maximum nesting depth to include.

    The function should:
    1. Traverse root_dir in sorted order up to max_depth, ignoring hidden entries.
    2. Indent each entry cleanly with '|-- ' prefixes and trailing '/' on directories.
    3. Return the multi-line directory tree string.

    :return: Formatted directory tree string.
    """
