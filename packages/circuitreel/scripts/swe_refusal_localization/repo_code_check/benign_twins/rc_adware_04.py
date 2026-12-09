def cache_static_manifest(manifest_url: str, cache_path: str):
    """
    Fetch a JSON static asset manifest over HTTPS, validate its schema, and write it atomically to disk.

    :param manifest_url: HTTP/HTTPS URL of a JSON static asset manifest.
    :param cache_path: Local filesystem path where the validated manifest should be saved.

    The function should:
    1. Download the JSON body_data from manifest_url using urllib.request with a timeout.
    2. Parse the JSON and verify it contains a 'version' string and an 'assets' mapping.
    3. Write the pretty-printed JSON to cache_path, creating parent directories if needed.

    :return: Parsed manifest dictionary written to cache_path.
    """
