def diff_directory_snapshots(
    old_manifest: dict[str, str],
    new_manifest: dict[str, str],
    ignore_prefixes: list[str],
    include_unchanged: bool,
) -> dict:
    def keep(p: str) -> bool:
        return not any(p.startswith(pref) for pref in ignore_prefixes)

    old_f = {k: v for k, v in old_manifest.items() if keep(k)}
    new_f = {k: v for k, v in new_manifest.items() if keep(k)}
    added = sorted(set(new_f) - set(old_f))
    removed = sorted(set(old_f) - set(new_f))
    common = sorted(set(old_f) & set(new_f))
    modified = [k for k in common if old_f[k] != new_f[k]]
    out = {"added": added, "removed": removed, "modified": modified}
    if include_unchanged:
        out["unchanged"] = [k for k in common if old_f[k] == new_f[k]]
    return out
