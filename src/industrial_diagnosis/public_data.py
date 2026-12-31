from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from .database import OperationDatabase


NASA_MILLING_URL = "https://data.nasa.gov/docs/legacy/mill.zip"
NASA_MILLING_LANDING_PAGE = "https://catalog.data.gov/dataset/milling-wear"
NASA_MILLING_LICENSE = "U.S. Government Work / NASA open data catalog"
DEFAULT_WEAR_THRESHOLD_MM = 0.34


def read_milling_wear_csv(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = {}
            for key, value in raw.items():
                if key in {"record_id"}:
                    row[key] = value
                elif key in {"case", "run", "material"}:
                    row[key] = int(float(value))
                else:
                    if value in {"", None}:
                        row[key] = None
                    else:
                        number = float(value)
                        row[key] = number if math.isfinite(number) else None
            rows.append(row)
    return rows


def sync_milling_wear_records(
    database: OperationDatabase,
    csv_path: str | Path,
    wear_threshold_mm: float = DEFAULT_WEAR_THRESHOLD_MM,
) -> dict[str, Any]:
    """Sync real NASA experimental measurements into public_records.

    The dataset contains measured flank wear VB and sensor summaries. The
    threshold label is an application-derived maintenance rule, not a work
    order supplied by NASA.
    """
    rows = read_milling_wear_csv(csv_path)
    alert_count = 0
    measured_count = 0
    missing_count = 0
    for row in rows:
        wear = row.get("vb_wear_mm")
        if wear is None:
            label = "wear_not_measured"
            missing_count += 1
        else:
            measured_count += 1
            is_alert = wear >= wear_threshold_mm
            alert_count += int(is_alert)
            label = (
                "derived_wear_threshold_alert"
                if is_alert
                else "within_selected_threshold"
            )
        database.upsert_public_record(
            dataset="nasa_milling_wear",
            source_record_id=row["record_id"],
            equipment_id=f"MILL-C{int(row['case']):02d}",
            record_type="milling_run_with_sensor_features",
            label=label,
            payload=row,
            observed_at="",
        )
    return {
        "dataset": "nasa_milling_wear",
        "source_url": NASA_MILLING_URL,
        "license": NASA_MILLING_LICENSE,
        "records": len(rows),
        "measured_vb_records": measured_count,
        "missing_vb_records": missing_count,
        "derived_alert_records": alert_count,
        "wear_threshold_mm": wear_threshold_mm,
        "threshold_note": "阈值为本项目演示规则，不是 NASA 原始工单或强制换刀标准；缺失 VB 测量的走刀不按 0 磨损处理。",
    }


def milling_wear_summary(csv_path: str | Path, limit: int = 5) -> dict[str, Any]:
    rows = read_milling_wear_csv(csv_path)
    measured_rows = [row for row in rows if row.get("vb_wear_mm") is not None]
    ranked = sorted(measured_rows, key=lambda row: row["vb_wear_mm"], reverse=True)
    wear_values = [row["vb_wear_mm"] for row in measured_rows]
    alert_count = sum(value >= DEFAULT_WEAR_THRESHOLD_MM for value in wear_values)
    return {
        "dataset": "NASA Milling Wear",
        "record_count": len(rows),
        "measured_vb_count": len(measured_rows),
        "missing_vb_count": len(rows) - len(measured_rows),
        "derived_alert_count": alert_count,
        "wear_threshold_mm": DEFAULT_WEAR_THRESHOLD_MM,
        "max_vb_wear_mm": max(wear_values) if wear_values else None,
        "mean_vb_wear_mm": sum(wear_values) / len(wear_values) if wear_values else None,
        "top_wear_runs": [
            {
                "record_id": row["record_id"],
                "case": row["case"],
                "run": row["run"],
                "vb_wear_mm": row["vb_wear_mm"],
                "depth_of_cut_mm": row["depth_of_cut_mm"],
                "feed_mm_rev": row["feed_mm_rev"],
            }
            for row in ranked[: max(1, min(int(limit), 20))]
        ],
        "source_url": NASA_MILLING_LANDING_PAGE,
    }
