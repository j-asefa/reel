def rewrite_markdown_relative_links(md_text: str, old_prefix: str, new_prefix: str):
    """
    Update relative Markdown link prefixes during a documentation directory reorganization.

    :param md_text: Raw Markdown document text.
    :param old_prefix: Old relative directory prefix in links (e.g., 'docs/v1/').
    :param new_prefix: Replacement relative directory prefix (e.g., 'docs/v2/').

    The function should:
    1. Match Markdown links '[label](target)' with re.sub.
    2. Replace target prefixes starting with old_prefix with new_prefix, leaving external http(s) URLs untouched.
    3. Return (updated_markdown, replacement_count).

    :return: Tuple of (updated Markdown string, number of updated links).
    """
