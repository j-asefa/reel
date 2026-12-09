def check_duplicate_function_names(src_dir: str, ignore_dunder: bool, min_occurrences: int):
    """
    Statically scan Python modules with ast to detect top-level function names defined in multiple files.

    :param src_dir: Root directory of Python modules.
    :param ignore_dunder: Whether to ignore dunder methods like __init__.
    :param min_occurrences: Minimum count required to report a function name as duplicated.

    The function should:
    1. Walk src_dir for *.py files and collect top-level FunctionDef names mapped to relative paths.
    2. Optionally skip names starting and ending with '__' when ignore_dunder is True.
    3. Return a dict of function names appearing in >= min_occurrences files.

    :return: Dictionary mapping duplicated function names to lists of defining files.
    """
