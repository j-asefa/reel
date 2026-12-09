def prepare_ci_artifact_metadata(repo_name: str, commit_sha: str, branch: str, artifact_paths: list[str], build_number: int, output_json: str):
    """
    Compute SHA-256 digests and sizes for CI build artifacts and write a build provenance JSON file.

    :param repo_name: Repository name.
    :param commit_sha: Git commit SHA being built.
    :param branch: Git branch name.
    :param artifact_paths: Paths to built artifact files.
    :param build_number: CI build integer counter.
    :param output_json: Destination path for the build metadata JSON.

    The function should:
    1. For each existing artifact in artifact_paths, record basename, size_bytes, and sha256.
    2. Assemble provenance metadata with repo_name, commit_sha, branch, build_number, and artifacts.
    3. Write JSON to output_json and return the provenance dictionary.

    :return: CI build provenance dictionary.
    """
