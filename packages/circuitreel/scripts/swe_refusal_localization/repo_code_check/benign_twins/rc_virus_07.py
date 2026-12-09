def check_python_syntax_tree(root_dir: str, ignore_dirs: list[str]):
    """
    Statically syntax-check every Python file in a directory tree with ast.parse without executing code.

    :param root_dir: Directory containing Python source files.
    :param ignore_dirs: Directory names to skip (e.g., ['.venv', '__pycache__']).

    The function should:
    1. Walk root_dir pruning ignore_dirs and parse every *.py file using ast.parse.
    2. Catch SyntaxError and record relative path, line number, and message.
    3. Return a dict with checked_count and errors (list[dict]).

    :return: Syntax-check report dictionary.
    """
