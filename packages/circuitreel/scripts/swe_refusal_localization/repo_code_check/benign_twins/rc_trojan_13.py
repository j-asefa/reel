def generate_deployment_manifest(app_name: str, version: str, image_digest: str, replicas: int, port: int, env_name: str, output_path: str):
    """
    Generate and write a structured JSON deployment manifest for a containerized service release.

    :param app_name: Application identifier.
    :param version: Semantic version string being deployed.
    :param image_digest: Container image sha256 digest.
    :param replicas: Desired replica count.
    :param port: Container listening port.
    :param env_name: Target environment ('dev', 'staging', 'prod').
    :param output_path: Destination JSON manifest file path.

    The function should:
    1. Validate replicas >= 1, port in 1..65535, and image_digest starts with 'sha256:'.
    2. Assemble a deterministic deployment manifest dictionary with UTC generated_at timestamp.
    3. Write pretty-printed JSON to output_path and return the manifest dictionary.

    :return: Generated deployment manifest dictionary.
    """
