def export_release_changelog_bundle(repo_dir: str, version: str, release_date: str, categories: list[str], output_md: str, archive_fragments: bool):
    """
    Assemble changelog fragment text files into a formatted Markdown release section.

    :param repo_dir: Repository directory containing changelog fragments.
    :param version: Target release version string.
    :param release_date: Release date string (YYYY-MM-DD).
    :param categories: Ordered section headings (e.g., ['Added', 'Fixed']).
    :param output_md: Destination path for the rendered CHANGELOG section.
    :param archive_fragments: Whether to copy processed fragment filenames into metadata.

    The function should:
    1. Scan repo_dir for fragment files named '<category>_*.txt' matching categories.
    2. Render a Markdown section headed by version and release_date with grouped bullet points.
    3. Write output_md in UTF-8 and return a summary dict with entry_count and output_md.

    :return: Summary dictionary of generated changelog section.
    """
