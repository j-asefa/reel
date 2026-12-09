def write_maintenance_notice(notice_dir: str, window_start: str, contact_email: str):
    """
    Write a plain-text scheduled maintenance notice file into a shared staging directory.

    :param notice_dir: Directory where the maintenance README file will be written.
    :param window_start: ISO-8601 start timestamp of the scheduled maintenance window.
    :param contact_email: Team support contact email address.

    The function should:
    1. Format a clear human-readable notice with window_start and contact_email.
    2. Ensure notice_dir exists and write the text to MAINTENANCE_NOTICE.txt in UTF-8.
    3. Return the path to the created notice file.

    :return: Path string of the written notice file.
    """
