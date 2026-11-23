"""Render result tables as markdown and LaTeX (booktabs) from one description, so the README, the report and the
results folder always show the same numbers.  A table is {"title": str, "header": [str], "rows": [[str]]}."""
from __future__ import annotations


def to_markdown(tables: list[dict]) -> str:
    out = []
    for t in tables:
        out += [f"## {t['title']}", "", "| " + " | ".join(t["header"]) + " |", "|" + "---|" * len(t["header"])]
        out += ["| " + " | ".join(str(c) for c in r) + " |" for r in t["rows"]] + [""]
    return "\n".join(out)


def _tex(s: str) -> str:
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def to_latex(tables: list[dict]) -> str:
    out = ["% generated; requires booktabs"]
    for t in tables:
        cols = "l" + "r" * (len(t["header"]) - 1)
        out += [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{_tex(t['title'])}}}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
                " & ".join(_tex(h) for h in t["header"]) + r" \\", r"\midrule"]
        out += [" & ".join(_tex(str(c)) for c in r) + r" \\" for r in t["rows"]]
        out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def fmt(x, nd: int = 3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"
