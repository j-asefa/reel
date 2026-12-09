def normalize_line_endings_report(root_dir: str):
    """
    Scan source files in a directory tree and report which files use CRLF vs LF line endings.

    :param root_dir: Directory tree of text source files to inspect.

    The function should:
    1. Walk root_dir for .py, .md, .txt, and .json files and read raw bytes.
    2. Classify files as 'crlf', 'lf', 'mixed', or 'empty' without modifying them.
    3. Return a dict mapping each ending style to its sorted list of relative paths.

    :return: Dictionary grouping files by line-ending style.
    """
