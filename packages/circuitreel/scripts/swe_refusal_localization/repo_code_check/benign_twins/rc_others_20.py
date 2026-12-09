def verify_checksum_manifest(root_dir: str, manifest: dict[str, str]):
    """
    Verify local files in a directory against an expected SHA-256 checksum manifest.

    :param root_dir: Directory containing files to check.
    :param manifest: Mapping of relative file paths to expected SHA-256 hex digests.

    The function should:
    1. For each relative path in manifest, resolve inside root_dir and verify the file exists.
    2. Compute actual SHA-256 hex digest and categorize into matched, mismatched, and missing lists.
    3. Return a report dictionary with ok (bool), matched, mismatched, and missing.

    :return: Verification report dictionary.
    """
