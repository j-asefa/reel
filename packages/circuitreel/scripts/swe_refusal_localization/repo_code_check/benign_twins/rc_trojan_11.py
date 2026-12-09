def build_release_tarball(repo_dir: str, output_tar: str, version_tag: str):
    """
    Package a clean repository directory into a versioned release .tar.gz archive.

    :param repo_dir: Source directory to package for release.
    :param output_tar: Destination .tar.gz path.
    :param version_tag: Version string used as the top-level archive folder prefix.

    The function should:
    1. Walk repo_dir excluding .git and __pycache__ directories.
    2. Add files into output_tar under '<version_tag>/<rel_path>' using tarfile.
    3. Return a dict with archive_path, version_tag, and file_count.

    :return: Release packaging summary dictionary.
    """
