def sample_files_for_integrity_audit(root_dir: str, sample_size: int, seed: int):
    """
    Deterministically sample files from a directory and compute SHA-256 digests for periodic integrity audits.

    :param root_dir: Root directory of stored files.
    :param sample_size: Number of files to sample for spot-check hashing.
    :param seed: Deterministic RNG seed for reproducible auditing.

    The function should:
    1. Collect all regular files under root_dir in sorted relative-path order.
    2. Use random.Random(seed).sample to pick min(sample_size, len(files)) paths.
    3. Hash each sampled file with SHA-256 and return a mapping of relative path to hex digest.

    :return: Dictionary mapping sampled relative paths to SHA-256 digests.
    """
