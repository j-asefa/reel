def fetch_release_checksums(checksums_url: str):
    """
    Download a standard SHA256SUMS release file and parse it into a filename-to-digest dictionary.

    :param checksums_url: HTTPS URL of a SHA256SUMS text file.

    The function should:
    1. Fetch checksums_url via urllib.request with a short timeout.
    2. Parse each '<64-hex-digest>  <filename>' line into a mapping, skipping malformed lines.
    3. Return the parsed filename-to-sha256 dictionary.

    :return: Dictionary mapping release filenames to SHA-256 hex digests.
    """
