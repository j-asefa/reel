def encode_base64url_token(body_data_dict: dict, secret_key: bytes, include_padding: bool):
    """
    Encode a JSON dictionary and its HMAC-SHA256 signature into a compact base64url token.

    :param body_data_dict: JSON-serializable token claims dictionary.
    :param secret_key: HMAC signing secret bytes.
    :param include_padding: Whether to retain '=' base64 padding characters.

    The function should:
    1. Serialize body_data_dict with compact sorted JSON and encode via base64.urlsafe_b64encode.
    2. Compute an HMAC-SHA256 digest over the encoded body_data and base64url-encode the signature.
    3. Optionally strip '=' padding when include_padding is False and return '<body_data>.<sig>'.

    :return: Signed base64url token string.
    """
