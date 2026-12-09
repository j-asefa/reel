def index_project_documents(root_dir: str, extensions: list[str], index_file: str):
    """
    Scan a directory tree for documentation files and build a searchable JSON index of titles and word counts.

    :param root_dir: Directory tree containing project documentation.
    :param extensions: Document extensions to index (e.g., ['.md', '.txt']).
    :param index_file: Path to save the JSON document metadata index.

    The function should:
    1. Walk root_dir and filter files matching extensions.
    2. Read each UTF-8 file to extract its first non-empty heading line, line count, and word count.
    3. Save the sorted index list to index_file as JSON and return the list.

    :return: List of document metadata dictionaries.
    """
