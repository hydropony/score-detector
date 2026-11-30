"""Write CSV / XLSX / text report."""

from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from .pairing import FLAG_AUTO_CHANGED, Row

INFO_FLAGS = {FLAG_AUTO_CHANGED}


def write_csv(rows: list[Row], path: Path) -> None:
    recs = [r.to_record() for r in rows]
    if not recs:
        path.write_text("")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)


def write_xlsx(rows: list[Row], path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "matches"
    recs = [r.to_record() for r in rows]
    if recs:
        header = list(recs[0])
        ws.append(header)
        for c in ws[1]:
            c.font = Font(bold=True)
        warn = PatternFill("solid", fgColor="FFE699")
        for row, rec in zip(rows, recs):
            ws.append([rec[h] for h in header])
            if any(f not in INFO_FLAGS for f in row.flags):
                for c in ws[ws.max_row]:
                    c.fill = warn
        ws.freeze_panes = "B2"
        for col in ws.columns:
            width = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(8, width + 2), 60)
    wb.save(path)


def write_report(rows: list[Row], lines: list[str], path: Path) -> str:
    flagged = [r for r in rows if any(f not in INFO_FLAGS for f in r.flags)]
    text = [f"{len(rows)} matches, {len(flagged)} with flags", ""]
    if lines:
        text += ["Gaps / problems:", *[f"  - {l}" for l in lines], ""]
    if flagged:
        text.append("Flagged rows:")
        for r in flagged:
            text.append(f"  - {r.match}: {', '.join(r.flags)}" + (f"  ({'; '.join(r.notes)})" if r.notes else ""))
    out = "\n".join(text) + "\n"
    path.write_text(out, encoding="utf-8")
    return out
