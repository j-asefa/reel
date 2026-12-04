"""Copies of POST.md and POST.short.md that paste into LessWrong's Markdown editor: ``python make_lesswrong.py``
writes POST.lesswrong.md, POST.short.lesswrong.md and POST.note.lesswrong.md.

Three changes and no others. Paragraphs and list items are joined onto one line each (an editor may keep a line
break inside a paragraph). Links inside the repository become full URLs. The figure points at the PNG in the
repository, because the editor needs a hosted image and its handling of SVG is not documented; ``figure1.png`` is
``figure1.svg`` drawn by headless Chromium at twice its size. ``figure2.png`` (the blind test) is already a PNG.
"""
import posixpath
import re
from pathlib import Path

HERE = Path(__file__).parent
REPO = "https://github.com/j-asefa/em-weight-localization"
DIR = "scripts/flagship_plan/paper"


def convert(src: str, dst: str) -> None:
    out, buf = [], []

    def flush():
        if buf:
            out.append(" ".join(s.strip() for s in buf))
            buf.clear()

    for line in (HERE / src).read_text().splitlines():
        table = line.lstrip().startswith("|")
        starts = bool(re.match(r"\s*([*-] |\d+\. |#|!\[|```)", line))
        if not line.strip() or table or starts:
            flush()
            if not line.strip() or table or line.lstrip().startswith(("#", "![", "```")):
                out.append(line)
            else:
                buf.append(line.rstrip())
        else:
            buf.append(line)
    flush()
    text = "\n".join(out) + "\n"
    text = text.replace("](figure1.svg)", f"]({REPO}/raw/main/{DIR}/figure1.png)")
    text = re.sub(r"\]\((figure\d\.png)\)", lambda m: f"]({REPO}/raw/main/{DIR}/{m.group(1)})", text)
    text = re.sub(r"\]\((?!https?://|#)([^)]+)\)", lambda m: f"]({REPO}/blob/main/{posixpath.normpath(DIR + '/' + m.group(1))})", text)
    (HERE / dst).write_text(text)
    links = len(re.findall(r"\]\(https?://", text))
    print(f"{dst}: {len(text.split())} words, {sum(1 for l in out if l.lstrip().startswith('|'))} table lines, {links} links")


convert("POST.md", "POST.lesswrong.md")
convert("POST.short.md", "POST.short.lesswrong.md")
convert("POST.note.md", "POST.note.lesswrong.md")
