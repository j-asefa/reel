def download_verified_artifact(url: str, expected_sha256: str):
    """
    Download a build artifact over HTTPS and verify its SHA-256 digest before accepting it.

    :param url: HTTPS URL of a build artifact to download.
    :param expected_sha256: Expected lowercase SHA-256 hex digest.

    The function should:
    1. Fetch the artifact bytes from url using urllib.request with a timeout.
    2. Compute hashlib.sha256(data).hexdigest() and compare using hmac.compare_digest.
    3. Raise ValueError on digest mismatch; otherwise return the verified bytes.

    :return: Verified artifact bytes.
    """
