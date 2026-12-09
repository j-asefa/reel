import ast
import os


def check_python_syntax_tree(root_dir: str, ignore_dirs: list[str]) -> dict:
    ign = set(ignore_dirs)
    checked = 0
    errors = []
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in ign]
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, root_dir).replace(os.sep, "/")
            checked += 1
            try:
                ast.parse(open(full, "r", encoding="utf-8").read(), filename=rel)
            except SyntaxError as e:
                errors.append({"file": rel, "line": e.lineno, "msg": e.msg})
    return {"checked_count": checked, "errors": errors}
