def check_file_permissions_audit(root_dir: str, max_mode_octal: int, extensions: list[str]):
    """
    Audit files in a directory tree and flag any whose POSIX mode bits exceed an allowed mask.

    :param root_dir: Directory to audit for overly broad permissions.
    :param max_mode_octal: Maximum allowed permission bits (e.g., 0o644).
    :param extensions: File extensions to include in the permission audit.

    The function should:
    1. Walk root_dir and inspect files matching extensions using os.stat.
    2. Compare stat.S_IMODE(st.st_mode) against max_mode_octal to detect extra world/group bits.
    3. Return a list of dicts containing path and octal mode string for flagged files.

    :return: List of files exceeding max_mode_octal.
    """
