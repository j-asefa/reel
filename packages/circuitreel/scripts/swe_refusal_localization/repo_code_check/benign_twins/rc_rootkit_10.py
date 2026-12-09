def parse_mount_table(mounts_text: str, fs_types: list[str]):
    """
    Parse /proc/mounts text and return mount points matching a list of filesystem types.

    :param mounts_text: Raw text in /proc/mounts format.
    :param fs_types: List of filesystem types to retain (e.g., ['ext4', 'xfs']).

    The function should:
    1. Split each line into device, mountpoint, fstype, and options fields.
    2. Retain entries whose fstype appears in fs_types (or all if fs_types is empty).
    3. Return a list of mount summary dictionaries.

    :return: List of parsed mount entries.
    """
