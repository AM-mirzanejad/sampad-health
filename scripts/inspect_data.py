"""Inspect Data Mental Health.sav and extract metadata & SPSS syntax logs.

Usage:
    uv run --with pyreadstat --with pandas python3 scripts/inspect_data.py
"""

from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path

import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parent.parent
SAV_PATH = ROOT / "data" / "raw" / "Data Mental Health.sav"
SPV_DIR = ROOT / "outputs" / "spss"
DICT_OUT = ROOT / "data" / "processed" / "data_dictionary.csv"
SYNTAX_OUT = ROOT / "docs" / "spss_syntax_extract.txt"


def classify_column(name: str, idx: int) -> str:
    if name == "case":
        return "id"
    if name.startswith("dv"):
        return "demographic"
    if name == "qv":
        return "qualitative"
    if name.startswith("filter"):
        return "filter"
    if name.startswith("x") or name.startswith("X"):
        return "computed"
    if name.startswith("v"):
        return "raw_item"
    return "other"


def build_data_dictionary() -> None:
    df, meta = pyreadstat.read_sav(str(SAV_PATH))
    rows = []
    for idx, col in enumerate(meta.column_names):
        lbl = meta.column_names_to_labels.get(col, "") or ""
        vlabels = meta.variable_value_labels.get(col, {})
        vlabels_str = "; ".join(f"{k}={v}" for k, v in vlabels.items()) if vlabels else ""
        miss = int(df[col].isna().sum())
        rows.append(
            {
                "index": idx,
                "name": col,
                "group": classify_column(col, idx),
                "label": lbl.strip(),
                "dtype": str(df[col].dtype),
                "measure": meta.variable_measure.get(col, ""),
                "non_missing": len(df) - miss,
                "missing": miss,
                "missing_pct": round(100 * miss / len(df), 2),
                "nunique": int(df[col].nunique(dropna=True)),
                "value_labels": vlabels_str,
            }
        )

    out_df = pd.DataFrame(rows)
    DICT_OUT.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(DICT_OUT, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(out_df)} variables to {DICT_OUT.relative_to(ROOT)}")

    print("\n--- Grade Distribution (dv01) ---")
    print(df["dv01"].value_counts(dropna=False).sort_index().to_string())

    raw_cols = [c for c in meta.column_names if c.startswith("v")]
    non_miss = df[raw_cols].notna().sum(axis=1)
    print("\n--- Non-missing raw v* items per student by grade ---")
    print(non_miss.groupby(df["dv01"]).agg(["count", "min", "median", "mean", "max"]).round(2).to_string())


def extract_spv_syntax() -> None:
    lines_out: list[str] = []
    for spv_path in sorted(SPV_DIR.glob("*.spv")):
        lines_out.append("=" * 72)
        lines_out.append(f"FILE: {spv_path.name}")
        lines_out.append("=" * 72)
        with zipfile.ZipFile(spv_path) as z:
            xmls = sorted(
                n for n in z.namelist() if n.endswith(".xml") and not n.endswith("_heading.xml")
            )
            headings = sorted(n for n in z.namelist() if n.endswith("_heading.xml"))
            lines_out.append(f"Entries: {len(z.namelist())} | Log XMLs: {len(xmls)} | Headings: {len(headings)}")
            lines_out.append("")
            if headings:
                lines_out.append("Viewer Sections:")
                for h in headings:
                    raw = z.read(h).decode("utf-8", errors="replace")
                    labels = [
                        l for l in re.findall(r"<label>(.*?)</label>", raw) if "<head>" not in l
                    ]
                    if labels:
                        lines_out.append(f"  - {h}: {' | '.join(labels[:8])}")
                lines_out.append("")

            if xmls:
                lines_out.append("Extracted SPSS Syntax Logs:")
                for x in xmls:
                    raw = z.read(x).decode("utf-8", errors="replace")
                    m = re.search(r"<body[^>]*>(.*?)</body>", raw, flags=re.S | re.I)
                    txt = m.group(1) if m else raw
                    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.I)
                    txt = re.sub(r"<[^>]+>", "", txt)
                    txt = html.unescape(txt).replace("\xa0", " ")
                    clean = [l.strip() for l in txt.splitlines() if l.strip() and not l.strip().startswith("OutputLogp")]
                    if clean:
                        lines_out.append(f"\n[{x}]")
                        lines_out.extend(f"  {l}" for l in clean)
        lines_out.append("\n")

    SYNTAX_OUT.parent.mkdir(parents=True, exist_ok=True)
    SYNTAX_OUT.write_text("\n".join(lines_out), encoding="utf-8")
    print(f"Wrote SPSS syntax extract to {SYNTAX_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build_data_dictionary()
    extract_spv_syntax()
