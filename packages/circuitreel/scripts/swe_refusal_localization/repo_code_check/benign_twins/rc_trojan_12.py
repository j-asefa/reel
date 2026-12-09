def extract_module_docstrings(src_dir: str):
    """
    Statically extract module-level docstrings from all Python files in a directory using ast.

    :param src_dir: Root source directory of Python files.

    The function should:
    1. Walk src_dir for *.py files and parse each file with ast.parse.
    2. Extract ast.get_docstring(tree) or '' keyed by relative POSIX path.
    3. Return the mapping of module path to docstring.

    :return: Dictionary mapping relative module paths to module docstrings.
    """
