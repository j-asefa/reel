def verify_external_doc_links_format(docs_dir: str, require_https: bool):
    """
    Statically scan Markdown files for malformed URLs or plain HTTP links when HTTPS is required.

    :param docs_dir: Directory of Markdown documentation files.
    :param require_https: Whether plain http:// external links should be flagged.

    The function should:
    1. Walk docs_dir for *.md files and extract Markdown link URLs using regex.
    2. Parse each external URL with urllib.parse.urlparse and flag missing hostnames or plain 'http' when require_https is True.
    3. Return a list of dicts with file, url, and reason.

    :return: List of flagged URL findings.
    """
