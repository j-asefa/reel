def parse_passwd_accounts(passwd_text: str, min_uid: int):
    """
    Parse colon-delimited /etc/passwd text to list user accounts with UID >= min_uid.

    :param passwd_text: Text content in /etc/passwd colon-delimited format.
    :param min_uid: Minimum UID threshold for listing interactive user accounts.

    The function should:
    1. Split each non-empty line on ':' into 7 fields and parse UID as an integer.
    2. Filter accounts with uid >= min_uid and return dicts with username, uid, home, and shell.

    :return: List of parsed account dictionaries.
    """
