def build_dependency_graph_ast(package_dir: str, package_name: str):
    """
    Build a static internal module dependency graph for a Python package using ast.

    :param package_dir: Root directory of a Python package.
    :param package_name: Top-level package name for filtering internal imports.

    The function should:
    1. Walk package_dir for *.py files and parse imports via ast.parse.
    2. Record internal edges from each module to imported submodules starting with package_name.
    3. Return a dict mapping module name to sorted list of internal dependencies.

    :return: Adjacency dictionary of internal module imports.
    """
