def diff_installed_packages(before_freeze: str, after_freeze: str, ignore_packages: list[str]):
    """
    Compare two `pip freeze` snapshots to report added, removed, and version-changed packages.

    :param before_freeze: Previous `pip freeze` text output.
    :param after_freeze: Current `pip freeze` text output.
    :param ignore_packages: Lowercase package names to omit from the diff.

    The function should:
    1. Parse 'pkg==version' lines into lowercase-keyed dictionaries, skipping ignore_packages.
    2. Compute sorted lists of added, removed, and changed (pkg, old_ver, new_ver) packages.
    3. Return the package diff summary dictionary.

    :return: Dictionary describing package additions, removals, and version updates.
    """
