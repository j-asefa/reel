def rekey_config_secrets_template(config_map: dict[str, str], prefix: str, vault_namespace: str, output_path: str):
    """
    Generate a secret-manager reference template replacing placeholder values with vault path pointers.

    :param config_map: Mapping of config key names to placeholder values.
    :param prefix: Prefix used to identify secret reference keys (e.g., 'SECRET_').
    :param vault_namespace: Target secret-manager namespace string.
    :param output_path: Destination path for the generated reference template JSON.

    The function should:
    1. Iterate over config_map; for keys starting with prefix, map to f'vault://{vault_namespace}/{key}'.
    2. Leave non-secret keys unchanged and write the resulting mapping to output_path as JSON.
    3. Return the transformed reference dictionary.

    :return: Dictionary with vault reference URIs.
    """
