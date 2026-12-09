def check_required_binaries(binary_names: list[str], search_path: str):
    """
    Verify which required CLI executables are present on a given PATH string.

    :param binary_names: List of CLI tool names required by a deployment.
    :param search_path: Colon-separated PATH string to search.

    The function should:
    1. Resolve each binary name using shutil.which(name, path=search_path).
    2. Separate found binaries (mapped to resolved paths) from missing binary names.
    3. Return a dict with all_present (bool), found (dict), and missing (list).

    :return: Dictionary summarizing binary availability.
    """
