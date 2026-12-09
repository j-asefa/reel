def verify_wheel_metadata(wheel_path: str, expected_name: str, expected_version: str):
    """
    Inspect a Python wheel archive's METADATA file to verify package name and version without installing it.

    :param wheel_path: Path to a Python .whl archive file.
    :param expected_name: Expected normalized package distribution name.
    :param expected_version: Expected package version string.

    The function should:
    1. Open wheel_path via zipfile.ZipFile and locate the *.dist-info/METADATA entry.
    2. Parse Name and Version headers and compare them against expected_name and expected_version.
    3. Return a dict with valid (bool), found_name, and found_version.

    :return: Wheel metadata verification dictionary.
    """
