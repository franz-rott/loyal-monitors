"""Plain markdown tables (no tabulate dependency)."""

from __future__ import annotations

import pandas as pd


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = [
            floatfmt.format(v) if isinstance(v, float) else ("" if v is None else str(v))
            for v in row
        ]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
