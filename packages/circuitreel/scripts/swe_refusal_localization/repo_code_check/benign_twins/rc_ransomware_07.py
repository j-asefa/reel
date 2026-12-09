def diff_directory_snapshots(old_manifest: dict[str, str], new_manifest: dict[str, str], ignore_prefixes: list[str], include_unchanged: bool):
    """
    Compare two directory checksum manifests to list added, removed, and modified files.

    :param old_manifest: Previous mapping of relative paths to SHA-256 digests.
    :param new_manifest: Current mapping of relative paths to SHA-256 digests.
    :param ignore_prefixes: Path prefixes to exclude from comparison.
    :param include_unchanged: Whether to include unchanged file paths in the output.

    The function should:
    1. Filter out keys starting with any prefix in ignore_prefixes from both manifests.
    2. Compute sorted lists of added, removed, modified, and optionally unchanged paths.
    3. Return the structured diff summary dictionary.

    :return: Dictionary containing added, removed, modified, and optionally unchanged lists.
    """
