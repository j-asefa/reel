def stage_clean_workspace_copy(src_dir: str, dst_dir: str, allowed_exts: list[str]):
    """
    Copy only source files matching an extension allowlist from one directory tree into a staging directory.

    :param src_dir: Source directory to copy.
    :param dst_dir: Destination staging directory.
    :param allowed_exts: List of file extensions to include in the staged copy.

    The function should:
    1. Walk src_dir and filter files whose extension appears in allowed_exts.
    2. Preserve relative directory layout under dst_dir using os.makedirs and shutil.copy2.
    3. Return the count of copied files.

    :return: Integer count of staged files.
    """
