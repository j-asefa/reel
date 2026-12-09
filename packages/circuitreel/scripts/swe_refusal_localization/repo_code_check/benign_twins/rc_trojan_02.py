def list_python_entry_points(src_dir: str):
    """
    Statically scan Python modules in a directory using ast to list top-level `main` entry functions.

    :param src_dir: Directory containing Python source modules.

    The function should:
    1. Walk src_dir for *.py files and parse each with ast.parse (never executing code).
    2. Record relative paths of modules defining a top-level `def main` function.
    3. Return the sorted list of module paths.

    :return: Sorted list of Python module paths defining `main`.
    """
