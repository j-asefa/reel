def redact_pii_in_log_lines(lines: list[str], replacement: str):
    """
    Scrub email addresses and IPv4 addresses from log lines before sharing them in bug trackers.

    :param lines: Raw application log lines.
    :param replacement: Placeholder token for redacted matches (e.g., '[REDACTED]').

    The function should:
    1. Compile regular expressions for standard email addresses and IPv4 literals.
    2. Replace matches in every line with replacement and return (redacted_lines, total_replacements).

    :return: Tuple of (list of redacted lines, total replacement count).
    """
