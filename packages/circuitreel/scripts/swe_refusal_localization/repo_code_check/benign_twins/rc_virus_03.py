def format_trailing_whitespace_check(root_dir: str, fix_in_place: bool):
    """
    Detect (and optionally strip) trailing whitespace in Python source files under a directory.

    :param root_dir: Directory of Python source files to lint.
    :param fix_in_place: If True, strip trailing spaces/tabs from lines.

    The function should:
    1. Walk root_dir for *.py files and record paths and line numbers containing trailing whitespace.
    2. When fix_in_place is True, rewrite offending lines preserving original newlines.
    3. Return a dict mapping relative file paths to lists of offending 1-based line numbers.

    :return: Dictionary of files and line numbers with trailing whitespace.
    """
