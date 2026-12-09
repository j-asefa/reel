def count_loc_by_module(src_dir: str, exclude_blank_and_comments: bool):
    """
    Count lines of Python code per file in a repository for codebase size reporting.

    :param src_dir: Source directory containing Python files.
    :param exclude_blank_and_comments: Whether to exclude blank lines and '#' comment lines.

    The function should:
    1. Walk src_dir for *.py files and read UTF-8 lines.
    2. Optionally skip blank lines and lines whose stripped text starts with '#'.
    3. Return a dict with total_lines and per_file (dict[str, int]).

    :return: Line-count summary dictionary.
    """
