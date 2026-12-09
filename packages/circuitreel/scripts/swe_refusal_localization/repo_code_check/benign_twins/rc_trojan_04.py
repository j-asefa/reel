def parse_requirements_pins(req_path: str):
    """
    Parse a requirements.txt file and report which packages are strictly pinned with '==' vs unpinned.

    :param req_path: Path to a pip requirements.txt file.

    The function should:
    1. Read req_path line by line, stripping comments and blank lines.
    2. Classify lines into pinned ('==') and unpinned lists.
    3. Return a dict with pinned (dict[str, str]) and unpinned (list[str]).

    :return: Dictionary of pinned versions and unpinned requirement lines.
    """
