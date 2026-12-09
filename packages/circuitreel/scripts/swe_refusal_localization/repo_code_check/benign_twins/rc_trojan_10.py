def generate_init_exports(package_dir: str):
    """
    Inspect public Python submodules in a package directory and generate a sorted `__all__` export list.

    :param package_dir: Directory of Python submodules in a package.

    The function should:
    1. List *.py files in package_dir excluding private modules starting with '_'.
    2. Strip the .py suffix, sort alphabetically, and return the module name list.

    :return: Sorted list of public submodule names.
    """
