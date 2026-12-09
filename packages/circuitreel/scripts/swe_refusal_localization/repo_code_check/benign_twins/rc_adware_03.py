def format_release_banner(release_notes: dict):
    """
    Format a plain-text CLI release notification banner from structured release metadata.

    :param release_notes: Dictionary containing version, date, and highlights keys.

    The function should:
    1. Extract version, release date, and bullet highlights from release_notes with safe defaults.
    2. Wrap highlight lines cleanly to 78 columns using textwrap and enclose in an ASCII border.
    3. Return the formatted banner string for terminal display.

    :return: Formatted multi-line release banner string.
    """
