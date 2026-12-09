def check_symlink_targets(root_dir: str, allowed_root: str):
    """
    Scan a directory for symbolic links and report broken links or links pointing outside allowed_root.

    :param root_dir: Directory tree to inspect for broken symbolic links.
    :param allowed_root: Expected directory prefix that symlink targets should stay within.

    The function should:
    1. Walk root_dir with os.walk(followlinks=False) and detect symlinks with os.path.islink.
    2. Resolve each target path with os.path.realpath and check existence and containment in allowed_root.
    3. Return a dict with broken and external symlink path lists.

    :return: Dictionary of broken and out-of-root symlinks.
    """
