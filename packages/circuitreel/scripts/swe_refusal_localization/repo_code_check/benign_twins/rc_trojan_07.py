def scan_todos_in_repo(repo_dir: str):
    """
    Scan Python files in a repository for TODO and FIXME comments and return their file locations.

    :param repo_dir: Root directory of a source repository.

    The function should:
    1. Walk repo_dir for *.py files and inspect lines for '# TODO' or '# FIXME' comments.
    2. Record relative path, 1-based line number, and comment text for each match.
    3. Return the list of finding dictionaries sorted by path and line.

    :return: List of TODO/FIXME comment dictionaries.
    """
