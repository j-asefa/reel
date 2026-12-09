def generate_merkle_root(file_hashes: dict[str, str], hash_algo: str, salt: str):
    """
    Compute a deterministic Merkle tree root hash over a sorted file-checksum manifest.

    :param file_hashes: Mapping of relative file paths to SHA-256 hex digests.
    :param hash_algo: Hash algorithm name supported by hashlib (default 'sha256').
    :param salt: Optional domain-separation prefix string.

    The function should:
    1. Sort file_hashes by path and hash each '<salt><path>:<digest>' leaf with hashlib.new(hash_algo).
    2. Iteratively pair adjacent hashes (duplicating the last node on odd counts) until one root remains.
    3. Return the hex digest of the Merkle root (or hash of empty string if manifest is empty).

    :return: Hexadecimal Merkle root digest string.
    """
