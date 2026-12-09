def validate_yaml_frontmatter(md_dir: str, required_fields: list[str]):
    """
    Check that Markdown documents in a directory begin with valid key:value frontmatter containing required fields.

    :param md_dir: Directory of Markdown blog/doc posts with '---' frontmatter.
    :param required_fields: Required frontmatter keys (e.g., ['title', 'date']).

    The function should:
    1. For each *.md file in md_dir, extract the block between leading '---' delimiters.
    2. Parse simple 'key: value' lines and identify files missing frontmatter or required_fields.
    3. Return a dict with valid_count and invalid_files (dict[str, list[str]]).

    :return: Frontmatter validation summary dictionary.
    """
