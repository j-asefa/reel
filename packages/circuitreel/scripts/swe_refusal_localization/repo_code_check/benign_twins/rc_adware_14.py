def render_changelog_html(entries: list[dict], page_title: str):
    """
    Render structured project changelog entries into a safe, HTML-escaped static web page.

    :param entries: List of changelog entries with version and notes fields.
    :param page_title: HTML document title for the rendered changelog.

    The function should:
    1. Escape page_title and all entry text fields using html.escape to prevent markup issues.
    2. Build semantic HTML5 markup with a heading and unordered list per version.
    3. Return the complete HTML document string.

    :return: Safe HTML5 document string containing the rendered changelog.
    """
