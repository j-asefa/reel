def summarize_git_diff_stats(diff_text: str):
    """
    Parse a unified diff text string and count modified files, added lines, and removed lines.

    :param diff_text: Unified diff text output from `git diff`.

    The function should:
    1. Track '+++ b/<path>' headers to collect modified filenames.
    2. Count content lines starting with '+' (not '+++') as additions and '-' (not '---') as deletions.
    3. Return a dict with files (list[str]), insertions (int), and deletions (int).

    :return: Dictionary summarizing unified diff statistics.
    """
