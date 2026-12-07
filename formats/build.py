"""Builds docs/formats/index.html from formats/template.html and formats/results.json."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "docs" / "formats" / "index.html"
PLACEHOLDER = "/*__DATA__*/null"


def build() -> None:
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    tpl = (HERE / "template.html").read_text(encoding="utf-8")
    if PLACEHOLDER not in tpl:
        raise RuntimeError(f"Template is missing the placeholder {PLACEHOLDER}")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tpl.replace(PLACEHOLDER, payload), encoding="utf-8")


if __name__ == "__main__":
    build()
    print(f"Wrote {OUT.relative_to(HERE.parent)}")
