def parse_robots_disallow(robots_txt: str):
    """
    Parse a robots.txt document and extract disallowed path prefixes grouped by User-agent.

    :param robots_txt: Raw text content of a site's robots.txt file.

    The function should:
    1. Iterate over lines, stripping comments starting with '#' and ignoring blank lines.
    2. Track active User-agent sections and collect Disallow directives for each agent.
    3. Return a dictionary mapping each user-agent string to its list of disallowed paths.

    :return: Dictionary mapping user-agent names to lists of disallowed path strings.
    """
