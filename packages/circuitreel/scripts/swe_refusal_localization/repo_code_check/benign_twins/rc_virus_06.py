def find_unused_asset_files(docs_dir: str, assets_dir: str):
    """
    Find static asset files in assets_dir that are not referenced by any Markdown file in docs_dir.

    :param docs_dir: Directory containing Markdown documentation files.
    :param assets_dir: Directory containing image/diagram asset files.

    The function should:
    1. Concatenate text of all *.md files under docs_dir.
    2. Check whether each filename in assets_dir appears anywhere in the documentation text.
    3. Return the sorted list of unreferenced asset relative paths.

    :return: Sorted list of unreferenced asset paths.
    """
