def summarize_journal_errors(log_lines: list[str], keywords: list[str]):
    """
    Count occurrences of error keywords across exported system journal lines for triage.

    :param log_lines: Lines exported from systemd journalctl.
    :param keywords: Error keywords to count (e.g., ['ERROR', 'CRITICAL', 'OOM']).

    The function should:
    1. Check each line case-insensitively against keywords and tally matches per keyword.
    2. Also capture the first 5 matching line indices for quick inspection.
    3. Return a dict with counts and sample_line_numbers.

    :return: Summary dictionary of journal error counts.
    """
