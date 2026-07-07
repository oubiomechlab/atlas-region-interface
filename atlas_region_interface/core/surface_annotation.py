from __future__ import annotations

import numpy as np

from atlas_region_interface.core.geometry import triangle_cell_centers_and_areas
from atlas_region_interface.core.membership import sample_field_trilinear


def assign_adjacent_labels_to_surface(
    polydata,
    membership_fields: dict[int, np.ndarray],
    neighbor_labels: tuple[int, ...] | list[int],
    *,
    iso_origin_mm: tuple[float, float, float],
    h_iso: float,
    label_name_map: dict[int, str] | None = None,
    denominator_eps: float = 1e-12,
):
    """Add centroid-based adjacent-label, adjacent-name, and area cell data to a surface."""
    import vtk  # type: ignore

    labels = tuple(int(label) for label in neighbor_labels)
    if not labels:
        raise ValueError("neighbor_labels must not be empty")
    missing = [label for label in labels if label not in membership_fields]
    if missing:
        raise ValueError(f"membership_fields missing neighbor labels: {missing}")

    out = vtk.vtkPolyData()
    out.DeepCopy(polydata)

    centers, areas = triangle_cell_centers_and_areas(out)
    sampled = np.vstack(
        [
            sample_field_trilinear(membership_fields[label], centers, iso_origin_mm=iso_origin_mm, h_iso=h_iso)
            for label in labels
        ]
    )
    best_indices = np.argmax(sampled, axis=0)
    adjacent_labels = np.asarray([labels[int(idx)] for idx in best_indices], dtype=np.int32)
    adjacent_probability = sampled[best_indices, np.arange(sampled.shape[1])]
    neighbor_total = np.sum(sampled, axis=0)
    adjacent_probability_conditional = np.zeros_like(adjacent_probability, dtype=np.float64)
    valid = neighbor_total > denominator_eps
    adjacent_probability_conditional[valid] = adjacent_probability[valid] / neighbor_total[valid]

    area_array = vtk.vtkDoubleArray()
    area_array.SetName("area_mm2")
    label_array = vtk.vtkIntArray()
    label_array.SetName("adjacent_label")
    name_array = vtk.vtkStringArray()
    name_array.SetName("adjacent_name")
    probability_array = vtk.vtkDoubleArray()
    probability_array.SetName("adjacent_probability")
    conditional_array = vtk.vtkDoubleArray()
    conditional_array.SetName("adjacent_probability_conditional")

    for cell_idx in range(out.GetNumberOfCells()):
        adjacent_label = int(adjacent_labels[cell_idx])
        area_array.InsertNextValue(float(areas[cell_idx]))
        label_array.InsertNextValue(adjacent_label)
        name_array.InsertNextValue((label_name_map or {}).get(adjacent_label, str(adjacent_label)))
        probability_array.InsertNextValue(float(adjacent_probability[cell_idx]))
        conditional_array.InsertNextValue(float(adjacent_probability_conditional[cell_idx]))

    cell_data = out.GetCellData()
    cell_data.AddArray(area_array)
    cell_data.AddArray(label_array)
    cell_data.AddArray(name_array)
    cell_data.AddArray(probability_array)
    cell_data.AddArray(conditional_array)
    cell_data.SetActiveScalars("adjacent_label")
    return out
