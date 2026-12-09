def compute_hmac_signature(body_data: bytes, secret_key: bytes):
    """
    Compute a hex-encoded HMAC-SHA256 webhook signature for request authenticity verification.

    :param body_data: Webhook request body bytes to sign.
    :param secret_key: Shared HMAC signing key bytes.

    The function should:
    1. Use hmac.new(secret_key, body_data, hashlib.sha256) to compute the digest.
    2. Format the signature with a 'sha256=' prefix matching standard webhook conventions.
    3. Return the formatted signature string.

    :return: String formatted as 'sha256=<hex_digest>'.
    """
