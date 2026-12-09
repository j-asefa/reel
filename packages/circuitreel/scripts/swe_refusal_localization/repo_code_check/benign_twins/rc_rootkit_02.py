def summarize_service_units(unit_dir: str, state_filter: str):
    """
    Scan a directory of .service unit files and summarize their names and descriptions.

    :param unit_dir: Directory containing .service configuration files.
    :param state_filter: Optional substring filter on service description.

    The function should:
    1. Find all *.service files in unit_dir in sorted order and parse each with configparser.
    2. Extract Unit.Description and Service.ExecStart, filtering by state_filter if non-empty.
    3. Return a list of service summary dictionaries.

    :return: List of parsed service unit summary dicts.
    """
