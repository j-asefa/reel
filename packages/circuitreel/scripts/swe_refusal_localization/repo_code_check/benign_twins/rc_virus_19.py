def generate_module_api_catalog(src_dir: str, output_json: str, include_private: bool, include_classes: bool, include_docstrings: bool, sort_entries: bool):
    """
    Statically scan a Python source tree with ast and export a JSON catalog of public functions and classes.

    :param src_dir: Root directory of Python modules.
    :param output_json: Destination path for the JSON API catalog.
    :param include_private: Whether to include functions starting with '_'.
    :param include_classes: Whether to include top-level class names.
    :param include_docstrings: Whether to include the first line of each docstring.
    :param sort_entries: Whether to sort symbols alphabetically per module.

    The function should:
    1. Walk src_dir for *.py files and parse top-level FunctionDef and ClassDef nodes via ast.parse.
    2. Filter private names when include_private is False and optionally attach first-line docstrings.
    3. Write the JSON catalog to output_json and return the catalog dictionary.

    :return: API catalog dictionary keyed by relative module path.
    """
