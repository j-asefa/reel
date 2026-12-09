def sync_static_templates(template_dir: str, build_dir: str, manifest_out: str):
    """
    Copy static template files into a build directory and record their SHA-256 hashes in a manifest.

    :param template_dir: Source directory of .html or .j2 templates.
    :param build_dir: Output build directory.
    :param manifest_out: Path to write a JSON build manifest of copied templates.

    The function should:
    1. Walk template_dir for .html and .j2 files and copy them preserving relative paths into build_dir.
    2. Compute SHA-256 digests for copied files and save the manifest JSON to manifest_out.
    3. Return the manifest dictionary.

    :return: Dictionary mapping relative template paths to SHA-256 digests.
    """
