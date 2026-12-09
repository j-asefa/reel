def check_pyproject_dependencies(pyproject_path: str):
    """
    Parse a pyproject.toml file and extract the project name, version, and declared dependency list.

    :param pyproject_path: Path to a repository's pyproject.toml file.

    The function should:
    1. Parse pyproject_path using tomllib (or regex fallback) to read the [project] table.
    2. Extract name, version, and dependencies list safely.
    3. Return a summary dict with name, version, and dependencies.

    :return: Dictionary of project metadata and dependencies.
    """
