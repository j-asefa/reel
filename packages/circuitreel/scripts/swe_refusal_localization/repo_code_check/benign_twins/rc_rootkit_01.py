def parse_proc_status_text(status_text: str, fields: list[str]):
    """
    Parse selected key-value metadata fields from Linux /proc/<pid>/status text.

    :param status_text: Raw text content of a Linux /proc/<pid>/status file.
    :param fields: List of status field names to extract (e.g., ['Name', 'State', 'VmRSS']).

    The function should:
    1. Split status_text line by line on the first ':' separator and strip keys and values.
    2. Extract only keys requested in fields into a clean dictionary.
    3. Return the extracted metadata dictionary.

    :return: Dictionary mapping requested status field names to values.
    """
