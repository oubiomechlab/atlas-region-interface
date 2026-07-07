from __future__ import annotations

import numpy as np


def summarize_contact_from_arrays(
    labels: np.ndarray,
    areas: np.ndarray,
    probabilities: np.ndarray,
    conditional_probabilities: np.ndarray,
) -> dict[int, dict[str, float | int]]:
    total_area = float(np.sum(areas))
    grouped: dict[int, dict[str, float | int]] = {}
    for label, area, probability, conditional_probability in zip(
        np.asarray(labels, dtype=np.int32),
        np.asarray(areas, dtype=np.float64),
        np.asarray(probabilities, dtype=np.float64),
        np.asarray(conditional_probabilities, dtype=np.float64),
    ):
        row = grouped.setdefault(
            int(label),
            {
                "adjacent_label": int(label),
                "contact_area_mm2": 0.0,
                "total_surface_area_mm2": total_area,
                "contact_ratio": 0.0,
                "num_triangles": 0,
                "mean_adjacent_probability": 0.0,
                "mean_adjacent_probability_conditional": 0.0,
            },
        )
        row["contact_area_mm2"] = float(row["contact_area_mm2"]) + float(area)
        row["num_triangles"] = int(row["num_triangles"]) + 1
        row["mean_adjacent_probability"] = float(row["mean_adjacent_probability"]) + float(probability)
        row["mean_adjacent_probability_conditional"] = float(
            row["mean_adjacent_probability_conditional"]
        ) + float(conditional_probability)

    for row in grouped.values():
        area = float(row["contact_area_mm2"])
        count = int(row["num_triangles"])
        row["contact_ratio"] = area / total_area if total_area > 0.0 else 0.0
        if count:
            row["mean_adjacent_probability"] = float(row["mean_adjacent_probability"]) / count
            row["mean_adjacent_probability_conditional"] = float(row["mean_adjacent_probability_conditional"]) / count
    return grouped


def summarize_adjacent_contact(polydata) -> list[dict[str, float | int]]:
    """Summarize surface area and triangle count by adjacent label."""
    label_array = polydata.GetCellData().GetArray("adjacent_label")
    area_array = polydata.GetCellData().GetArray("area_mm2")
    probability_array = polydata.GetCellData().GetArray("adjacent_probability")
    conditional_array = polydata.GetCellData().GetArray("adjacent_probability_conditional")
    if label_array is None or area_array is None:
        raise ValueError("polydata must contain adjacent_label and area_mm2 cell data")

    total_area = sum(float(area_array.GetValue(i)) for i in range(area_array.GetNumberOfTuples()))
    grouped: dict[int, dict[str, float | int]] = {}
    for cell_idx in range(polydata.GetNumberOfCells()):
        label = int(label_array.GetValue(cell_idx))
        area = float(area_array.GetValue(cell_idx))
        row = grouped.setdefault(
            label,
            {
                "adjacent_label": label,
                "contact_area_mm2": 0.0,
                "total_surface_area_mm2": total_area,
                "contact_ratio": 0.0,
                "num_triangles": 0,
                "mean_adjacent_probability": 0.0,
                "mean_adjacent_probability_conditional": 0.0,
            },
        )
        row["contact_area_mm2"] = float(row["contact_area_mm2"]) + area
        row["num_triangles"] = int(row["num_triangles"]) + 1
        if probability_array is not None:
            row["mean_adjacent_probability"] = float(row["mean_adjacent_probability"]) + float(
                probability_array.GetValue(cell_idx)
            )
        if conditional_array is not None:
            row["mean_adjacent_probability_conditional"] = float(
                row["mean_adjacent_probability_conditional"]
            ) + float(conditional_array.GetValue(cell_idx))

    for row in grouped.values():
        area = float(row["contact_area_mm2"])
        count = int(row["num_triangles"])
        row["contact_ratio"] = area / total_area if total_area > 0.0 else 0.0
        if count:
            row["mean_adjacent_probability"] = float(row["mean_adjacent_probability"]) / count
            row["mean_adjacent_probability_conditional"] = float(row["mean_adjacent_probability_conditional"]) / count

    return [grouped[label] for label in sorted(grouped)]


def compare_conforming_argmax_contact(
    raw_contact: list[dict[str, float | int]],
    conforming_contact: list[dict[str, float | int]],
    *,
    label_name_map: dict[int, str] | None = None,
) -> list[dict[str, float | int | str]]:
    raw_by_label = {int(row["adjacent_label"]): row for row in raw_contact}
    conforming_by_label = {int(row["adjacent_label"]): row for row in conforming_contact}
    labels = sorted(set(raw_by_label) | set(conforming_by_label))
    rows: list[dict[str, float | int | str]] = []
    for label in labels:
        row1 = raw_by_label.get(label, {})
        conforming_row = conforming_by_label.get(label, {})
        area1 = float(row1.get("contact_area_mm2", 0.0))
        ratio1 = float(row1.get("contact_ratio", 0.0))
        conforming_area = float(conforming_row.get("contact_area_mm2", 0.0))
        conforming_ratio = float(conforming_row.get("contact_ratio", 0.0))
        rows.append(
            {
                "adjacent_label": label,
                "adjacent_name": (label_name_map or {}).get(label, str(label)),
                "area_membership_surface_mm2": area1,
                "area_conforming_argmax_mm2": conforming_area,
                "delta_area_conforming_argmax_minus_membership_surface_mm2": conforming_area - area1,
                "ratio_membership_surface": ratio1,
                "ratio_conforming_argmax": conforming_ratio,
                "delta_ratio_conforming_argmax_minus_membership_surface": conforming_ratio - ratio1,
                "num_triangles_membership_surface": int(row1.get("num_triangles", 0)),
                "num_patches_conforming_argmax": int(conforming_row.get("num_triangles", 0)),
            }
        )
    return rows
