"""Draw the README charts from a saved request diff run.

    python make_charts.py results/diff_<date>_standard_<model>.json

Writes docs/time.svg and docs/tokens.svg. Makes no API calls.
"""

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
LABELS = {"plain": "Plain loop", "langgraph": "LangGraph", "langchain": "LangGraph + LangChain", "crewai": "CrewAI", "adk": "Google ADK",
          "agent_framework": "Microsoft Agent Framework"}
W, LEFT, RIGHT, TOP, ROW, BAR = 760, 190, 70, 92, 38, 20

# Colours follow the reader's light or dark setting. Text never uses a series colour.
STYLE = """<style>
.bg{fill:#ffffff}.t1{fill:#191919}.t2{fill:#666666}.axis{stroke:#c2c2c2}.s1{fill:#257de0}.s2{fill:#f47230}.s3{fill:#00b894}
text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:13px}.title{font-size:16px;font-weight:600}
@media (prefers-color-scheme:dark){.bg{fill:#191919}.t1{fill:#efefef}.t2{fill:#9c9c9c}.axis{stroke:#474747}
.s1{fill:#338ced}.s2{fill:#e76624}.s3{fill:#00a888}}
</style>"""


def _bar(x: float, y: float, w: float, cls: str, value: float, rounded: bool) -> str:
    """A bar, square at the start. The last one in a row gets a rounded end."""
    r = min(4, w / 2) if rounded else 0
    return (f'<path class="{cls}" data-ms="{value:g}" d="M{x:.1f},{y}H{x + w - r:.1f}Q{x + w:.1f},{y} {x + w:.1f},{y + r}'
            f'V{y + BAR - r}Q{x + w:.1f},{y + BAR} {x + w - r:.1f},{y + BAR}H{x:.1f}Z"/>')


def _frame(title: str, subtitle: str, rows: int, body: str) -> str:
    h = TOP + rows * ROW + 8
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" role="img" '
            f'aria-label="{title}">{STYLE}<rect class="bg" width="{W}" height="{h}" rx="6"/>'
            f'<text class="t1 title" x="16" y="28">{title}</text><text class="t2" x="16" y="48">{subtitle}</text>'
            f'{body}<line class="axis" x1="{LEFT}" x2="{LEFT}" y1="{TOP - 6}" y2="{h - 10}"/></svg>\n')


def _row(i: int, fw: str) -> tuple[float, str]:
    y = TOP + i * ROW
    return y, f'<text class="t1" x="{LEFT - 10}" y="{y + 15}" text-anchor="end">{LABELS[fw]}</text>'


def time_chart(metrics: dict[str, Any], note: str) -> str:
    """Average time per run, split into model, extra API calls, and the framework's own code plus tools."""
    rows = []
    for fw, m in metrics.items():
        b = m["breakdown"]
        if b["llm_ms"] is not None:
            rows.append((fw, [b["llm_ms"], b["other_api_ms"], b["framework_ms"] + b["tool_ms"]]))
    scale = (W - LEFT - RIGHT) / max(sum(parts) for _, parts in rows)
    body = ""
    x = float(LEFT)
    for n, name in enumerate(("Waiting for the model", "Extra API calls", "Framework code and tools"), 1):
        body += f'<rect class="s{n}" x="{x}" y="62" width="10" height="10" rx="2"/><text class="t2" x="{x + 15}" y="71">{name}</text>'
        x += 180
    for i, (fw, parts) in enumerate(rows):
        y, label = _row(i, fw)
        body += label
        x = float(LEFT)
        drawn = [(n, v) for n, v in enumerate(parts, 1) if v > 0]
        for n, v in drawn:
            last = n == drawn[-1][0]
            gap = 0 if last else min(2.0, v * scale / 2)  # background shows between the segments
            body += _bar(x, y, v * scale - gap, f"s{n}", v, last)
            x += v * scale
        body += f'<text class="t1" x="{x + 8:.1f}" y="{y + 15}">{sum(parts) / 1000:.2f} s</text>'
    return _frame("Average time per run", note, len(rows), body)


def token_chart(metrics: dict[str, Any], note: str) -> str:
    """Prompt tokens each framework adds to the first request, compared with the plain loop."""
    rows = [(fw, m["extra_first_call_tokens"]) for fw, m in metrics.items() if m["extra_first_call_tokens"] is not None]
    scale = (W - LEFT - RIGHT) / max(1, *(v for _, v in rows))
    body = ""
    for i, (fw, v) in enumerate(rows):
        y, label = _row(i, fw)
        w = max(0.0, v) * scale
        body += label + (_bar(LEFT, y, w, "s1", v, True) if w else "")
        body += f'<text class="t1" x="{LEFT + w + 8:.1f}" y="{y + 15}">{f"{v:+.0f}" if round(v) else "0"}</text>'
    return _frame("Prompt tokens added to the first request", note, len(rows), body)


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("fake") or data.get("status") != "finished":
        sys.exit(f"{path.name} is a dry run or did not finish; charts need a finished real run")
    return data


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    from request_diff import SUITES, analyze  # imported here because it loads slowly

    data = load(Path(sys.argv[1]))
    queries = data.get("queries") or SUITES[data.get("suite") or "standard"]
    metrics = analyze(data["runs"], queries)["metrics"]
    repeats = data.get("repeats") or 1
    where = f"{data['model_label']}, {len(queries)} queries, {repeats} run{'s' if repeats > 1 else ''} each, {data['started_at'][:10]}"
    out = HERE / "docs"
    out.mkdir(exist_ok=True)
    (out / "time.svg").write_text(time_chart(metrics, where), encoding="utf-8")
    (out / "tokens.svg").write_text(token_chart(metrics, "Compared with the plain loop. " + where), encoding="utf-8")
    print("wrote docs/time.svg and docs/tokens.svg")


if __name__ == "__main__":
    main()
