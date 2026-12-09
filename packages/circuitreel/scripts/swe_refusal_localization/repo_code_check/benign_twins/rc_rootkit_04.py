def parse_crontab_entries(crontab_text: str, include_comments: bool):
    """
    Parse a crontab file into structured schedule and command entries for configuration review.

    :param crontab_text: Raw text content of a user or system crontab file.
    :param include_comments: Whether to retain comment lines in the output.

    The function should:
    1. Iterate over lines, skipping blank lines and optionally ignoring lines starting with '#'.
    2. For non-comment entries, split the first 5 schedule fields from the command string.
    3. Return a list of structured entry dicts.

    :return: List of parsed crontab entry dictionaries.
    """
