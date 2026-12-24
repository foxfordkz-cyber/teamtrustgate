"""``python -m demo.record``: run ``python -m demo`` with the lines below and save it as docs/demo.svg.

The SVG holds the text that the command printed, shown line by line with CSS animation.
"""
import os
import subprocess
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SVG = ROOT / "docs" / "demo.svg"
TYPED = (
    "Нужна выгрузка счетов",
    "Клиент Acme, CSV за месяц, сейчас бухгалтер копирует счета вручную",
    "1",
    "q",
)

COLUMNS, ROWS = 92, 31
CHAR, LINE, PAD, BAR = 7.83, 19, 18, 34
COLORS = {"you": "#7cc4ff", "bot": "#edf1f5", "jira": "#ffd08a", "note": "#94a3b5"}
STYLE = """\
text{font:13px ui-monospace,"Cascadia Mono",Consolas,Menlo,"DejaVu Sans Mono",monospace;white-space:pre}
.b,.s{animation:DURATIONs step-end infinite}
@media (prefers-reduced-motion:reduce){.b,.s{animation:none}}
"""


def capture() -> str:
    """What a person sees after typing the lines."""
    result = subprocess.run(
        [sys.executable, "-m", "demo"], cwd=ROOT, input="\n".join(TYPED) + "\n",
        env={**os.environ, "COLUMNS": str(COLUMNS)}, capture_output=True, encoding="utf-8", check=True,
    )
    return result.stdout


def blocks(output: str) -> list[tuple[str, float, list[str]]]:
    """Lines that appear together: colour, seconds until the next block, text."""
    result = [("you", 1.0, ["$ python -m demo"]), ("note", 5.0, [])]
    for line in output.splitlines():
        if line.startswith("you> "):
            result.append(("you", 1.2, [line]))
        elif line.startswith("bot> "):
            result.append(("bot", 0.7, [line]))
        elif line.startswith("The issue that"):
            result[-1] = (*result[-1][:1], 3.0, result[-1][2])
            result.append(("jira", 5.0, [line]))
        elif line.startswith(("[Offline", "This is a", "The bot asks", "The dialogue", "The demo is")):
            if result[-1][0] != "note":
                result.append(("note", 4.5, []))
            result[-1][2].append(line)
        else:
            result[-1][2].append(line)
    return result


def render(output: str) -> str:
    parts = blocks(output)
    total = sum(pause for _, pause, _ in parts)
    width, height = round(COLUMNS * CHAR + 2 * PAD), ROWS * LINE + PAD + BAR
    rules, body, scroll = [], [], ["0%{transform:translateY(0)}"]
    row = shift = 0
    clock = 0.0
    for number, (role, pause, lines) in enumerate(parts):
        moment = f"{100 * clock / total:.2f}%"
        if number:
            rules.append(f"@keyframes b{number}{{0%{{opacity:0}}{moment}{{opacity:1}}}}")
        body.append(f'<g class="b" style="animation-name:b{number}" fill="{COLORS[role]}">')
        for line in lines:
            row += 1
            if line:
                body.append(f'<text x="{PAD}" y="{BAR + row * LINE}">{escape(line)}</text>')
        body.append("</g>")
        if row > ROWS:
            shift = (row - ROWS) * LINE
            scroll.append(f"{moment}{{transform:translateY(-{shift}px)}}")
        clock += pause
    rules.append(f"@keyframes scroll{{{''.join(scroll)}}}")
    style = STYLE.replace("DURATION", f"{total:.1f}") + "\n".join(rules)
    return "\n".join((
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
        "<title>A run of python -m demo: a request, a question, a preview, a confirmation and the issue</title>",
        f"<style>{style}</style>",
        f'<clipPath id="screen"><rect y="{BAR}" width="{width}" height="{height - BAR}"/></clipPath>',
        f'<rect width="{width}" height="{height}" rx="8" fill="#17202b"/>',
        f'<text x="{PAD}" y="22" fill="{COLORS["note"]}">offline demo, a recording of python -m demo</text>',
        f'<path d="M0 {BAR - .5}H{width}" stroke="#2c3a4a"/>',
        '<g clip-path="url(#screen)">',
        f'<g class="s" style="animation-name:scroll;transform:translateY(-{shift}px)">',
        *body,
        "</g></g></svg>\n",
    ))


if __name__ == "__main__":
    SVG.parent.mkdir(exist_ok=True)
    SVG.write_text(render(capture()), encoding="utf-8", newline="\n")
    print(f"{SVG.relative_to(ROOT)}: {SVG.stat().st_size} bytes")
