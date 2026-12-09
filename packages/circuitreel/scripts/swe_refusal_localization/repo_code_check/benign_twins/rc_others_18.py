def parse_semver_tag(tag: str, strip_v_prefix: bool):
    """
    Parse a semantic version string into major, minor, patch, and optional prerelease components.

    :param tag: Version tag string such as 'v1.4.2-rc1'.
    :param strip_v_prefix: Whether a leading 'v' prefix is permitted.

    The function should:
    1. Optionally strip a leading 'v' when strip_v_prefix is True.
    2. Match against the semantic versioning pattern using re.fullmatch.
    3. Return a dict with major, minor, patch (ints) and prerelease (str | None), raising ValueError if invalid.

    :return: Parsed semantic version dictionary.
    """
