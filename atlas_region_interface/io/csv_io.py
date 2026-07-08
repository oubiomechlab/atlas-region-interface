from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping


def _fieldnames_from_rows(rows: list[Mapping[str, object]]) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    return fieldnames


def write_dict_rows_csv(path: Path, rows: list[Mapping[str, object]]) -> None:
    """Write dictionaries as CSV using the union of keys in encounter order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _fieldnames_from_rows(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not fieldnames:
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
