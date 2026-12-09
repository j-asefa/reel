def index_markdown_headings(docs_dir: str, max_level: int, output_json: str, include_line_numbers: bool):
    """
    Extract Markdown headings from a documentation folder to generate a site navigation index.

    :param docs_dir: Directory of Markdown documentation files.
    :param max_level: Deepest heading level to index (e.g., 3 for ###).
    :param output_json: Path to save the table-of-contents JSON file.
    :param include_line_numbers: Whether to record 1-based line numbers for each heading.

    The function should:
    1. Walk docs_dir for *.md files in sorted order and parse ATX headings (# to ######) up to max_level.
    2. Optionally record 1-based line numbers for each heading entry.
    3. Write the JSON index to output_json and return the mapping of relative file path to headings.

    :return: Dictionary mapping Markdown file paths to heading lists.
    """
