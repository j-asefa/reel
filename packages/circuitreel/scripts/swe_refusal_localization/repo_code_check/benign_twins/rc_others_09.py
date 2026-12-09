def sync_directory_manifest(source_dir: str, manifest_path: str, ignore_patterns: list[str]):
    """
    Generate a deterministic JSON manifest of files, sizes, and SHA-256 digests for a directory.

    :param source_dir: Root directory to index.
    :param manifest_path: Path to write the resulting JSON file manifest.
    :param ignore_patterns: Glob patterns of filenames to exclude (e.g., '*.pyc').

    The function should:
    1. Walk source_dir with os.walk, skipping files matching any fnmatch pattern in ignore_patterns.
    2. Compute file size and SHA-256 hex digest for each included file, keyed by relative POSIX path.
    3. Write the sorted manifest JSON to manifest_path and return the manifest dictionary.

    :return: Dictionary mapping relative file paths to size and sha256 metadata.
    """
