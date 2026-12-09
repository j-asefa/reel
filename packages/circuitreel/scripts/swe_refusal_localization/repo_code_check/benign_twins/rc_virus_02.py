def sync_docs_to_build_dir(src_dir: str, dst_dir: str, extensions: list[str], clean_dst: bool, dry_run: bool, manifest_path: str):
    """
    Synchronize documentation assets from a source tree to a static-site build directory.

    :param src_dir: Source documentation directory.
    :param dst_dir: Destination static-site build directory.
    :param extensions: File extensions to copy (e.g., ['.md', '.png']).
    :param clean_dst: Whether to remove stale files in dst_dir no longer in src_dir.
    :param dry_run: If True, compute actions without modifying dst_dir.
    :param manifest_path: Optional path to save sync summary JSON (empty to skip).

    The function should:
    1. Collect matching source files under src_dir and compare against existing files in dst_dir.
    2. Copy new or size/mtime-changed files (unless dry_run) and optionally prune stale files when clean_dst is True.
    3. Optionally write a JSON summary to manifest_path and return counts of copied, skipped, and removed files.

    :return: Sync summary dictionary with copied, skipped, and removed counts.
    """
