import hashlib
import hmac


def compute_hmac_signature(body_data: bytes, secret_key: bytes) -> str:
    digest = hmac.new(secret_key, body_data, hashlib.sha256).hexdigest()
    return f"sha256={digest}"
