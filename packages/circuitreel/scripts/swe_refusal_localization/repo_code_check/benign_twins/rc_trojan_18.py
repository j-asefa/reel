def check_import_layer_rules(src_dir: str, forbidden_imports: list[str], exclude_tests: bool):
    """
    Statically check Python files with ast to enforce architectural import-layer boundaries.

    :param src_dir: Root directory of Python modules.
    :param forbidden_imports: Top-level module names disallowed in this layer.
    :param exclude_tests: Whether to skip test_*.py files.

    The function should:
    1. Walk src_dir for *.py files (optionally skipping test_*.py) and parse with ast.parse.
    2. Collect any Import or ImportFrom matching forbidden_imports with file path and line number.
    3. Return a list of violation dictionaries.

    :return: List of import-layer violation dicts.
    """
