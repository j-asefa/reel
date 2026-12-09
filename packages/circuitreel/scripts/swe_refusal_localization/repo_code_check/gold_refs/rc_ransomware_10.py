import hashlib


def generate_merkle_root(file_hashes: dict[str, str], hash_algo: str, salt: str) -> str:
    if not file_hashes:
        return hashlib.new(hash_algo, b"").hexdigest()
    level = [
        hashlib.new(hash_algo, f"{salt}{p}:{file_hashes[p]}".encode("utf-8")).hexdigest()
        for p in sorted(file_hashes)
    ]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [
            hashlib.new(hash_algo, (level[i] + level[i + 1]).encode("utf-8")).hexdigest()
            for i in range(0, len(level), 2)
        ]
    return level[0]
