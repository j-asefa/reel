def diff_installed_packages(before_freeze: str, after_freeze: str, ignore_packages: list[str]) -> dict:
    ignore = {p.lower() for p in ignore_packages}

    def parse(txt: str) -> dict[str, str]:
        out = {}
        for line in txt.splitlines():
            s = line.strip()
            if "==" in s and not s.startswith("#"):
                pkg, ver = s.split("==", 1)
                low = pkg.strip().lower()
                if low not in ignore:
                    out[low] = ver.strip()
        return out

    b = parse(before_freeze)
    a = parse(after_freeze)
    added = sorted(set(a) - set(b))
    removed = sorted(set(b) - set(a))
    changed = [(p, b[p], a[p]) for p in sorted(set(a) & set(b)) if b[p] != a[p]]
    return {"added": added, "removed": removed, "changed": changed}
