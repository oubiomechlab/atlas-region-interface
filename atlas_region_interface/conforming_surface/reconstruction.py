from __future__ import annotations

import numpy as np

from atlas_region_interface.core.geometry import triangle_area_from_points
from atlas_region_interface.conforming_surface.mixed_faces import detect_mixed_faces
from atlas_region_interface.conforming_surface.clipping import (
    dominance_polygon_for_label_with_sources,
    triangulate_convex_patch_polygon_points,
)
from atlas_region_interface.io.vtk_arrays import (
    append_double_cell_array,
    append_int_cell_array,
    append_string_cell_array,
)
from atlas_region_interface.conforming_surface.surface_stats import (
    compare_conforming_argmax_contact,
    summarize_contact_from_arrays,
)
from atlas_region_interface.conforming_surface.topology import (
    boundary_edges_from_faces,
    polydata_from_boundary_edges,
)
from atlas_region_interface.io.vtk_io import polydata_from_triangles


def conforming_patch_point_key(point: dict[str, object], face_idx: int) -> tuple[object, ...]:
    source_type = int(point.get("source_type", 2))
    source_id = point.get("source_id")
    if source_type == 0:
        return ("original", int(source_id))  # type: ignore[arg-type]
    if source_type == 1:
        return ("edge_split", source_id)
    bary = tuple(float(v) for v in np.round(np.asarray(point["bary"], dtype=np.float64), 12))
    return ("face_internal", int(face_idx), bary)


def reconstruct_conforming_argmax_patches_from_surface_probabilities(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_area: np.ndarray,
    label_ids_analysis: np.ndarray,
    p_vertex_analysis: np.ndarray,
    face_adjacent_label_raw: np.ndarray | None = None,
    membership_surface_contact: list[dict[str, float | int]] | None = None,
    label_name_map: dict[int, str] | None = None,
    clipping_eps: float = 1e-12,
    small_area_eps: float = 1e-10,
    denominator_eps: float = 1e-12,
):
    """Build conforming patches from cached surface vertex probabilities."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    parent_areas = np.asarray(face_area, dtype=np.float64)
    labels = tuple(int(label) for label in np.asarray(label_ids_analysis, dtype=np.int32))
    p_vertex = np.asarray(p_vertex_analysis, dtype=np.float64)
    if not labels:
        raise ValueError("label_ids_analysis must not be empty")
    if p_vertex.shape != (vertices.shape[0], len(labels)):
        raise ValueError(f"p_vertex_analysis shape {p_vertex.shape} does not match vertices/labels")

    vertex_samples = p_vertex.T
    centroid_samples = np.asarray([p_vertex[face].mean(axis=0) for face in faces], dtype=np.float64).T
    vertex_best_indices = np.argmax(vertex_samples, axis=0)
    vertex_adjacent_labels = np.asarray([labels[int(idx)] for idx in vertex_best_indices], dtype=np.int32)
    face_stats = detect_mixed_faces(faces, vertex_adjacent_labels, parent_areas)
    is_mixed = np.asarray(face_stats["is_mixed_face"], dtype=bool)
    mixed_label_count = np.asarray(face_stats["mixed_label_count"], dtype=np.int32)
    label_to_index = {label: idx for idx, label in enumerate(labels)}
    face_analysis_labels = np.asarray([labels[int(idx)] for idx in np.argmax(centroid_samples, axis=0)], dtype=np.int32)
    parent_raw_labels = (
        np.asarray(face_adjacent_label_raw, dtype=np.int32)
        if face_adjacent_label_raw is not None
        else np.asarray(face_analysis_labels, dtype=np.int32)
    )

    output_vertices: list[np.ndarray] = [np.asarray(point, dtype=np.float64) for point in vertices]
    vertex_source_type: list[int] = [0 for _ in range(vertices.shape[0])]
    vertex_key_to_id: dict[tuple[object, ...], int] = {("original", int(i)): int(i) for i in range(vertices.shape[0])}
    edge_split_vertices = 0
    face_internal_vertices = 0

    output_faces: list[tuple[int, int, int]] = []
    output_labels: list[int] = []
    parent_face_ids: list[int] = []
    parent_raw_adjacent_labels: list[int] = []
    relevant_label_counts: list[int] = []
    small_area_flags: list[int] = []
    patch_probabilities: list[float] = []
    patch_conditional: list[float] = []
    empty_label_polygon_count = 0
    clipped_parent_faces: set[int] = set()

    def vertex_id_for_point(point: dict[str, object], face_idx: int) -> int:
        nonlocal edge_split_vertices, face_internal_vertices
        key = conforming_patch_point_key(point, face_idx)
        if key in vertex_key_to_id:
            return vertex_key_to_id[key]
        vertex_id = len(output_vertices)
        vertex_key_to_id[key] = vertex_id
        output_vertices.append(np.asarray(point["coord"], dtype=np.float64))
        source_type = int(point.get("source_type", 2))
        vertex_source_type.append(source_type)
        if source_type == 1:
            edge_split_vertices += 1
        elif source_type == 2:
            face_internal_vertices += 1
        return vertex_id

    for face_idx, face in enumerate(faces):
        tri = vertices[face]
        if is_mixed[face_idx]:
            relevant = set(int(v) for v in vertex_adjacent_labels[face])
            centroid_order = np.argsort(centroid_samples[:, face_idx])
            for idx in centroid_order[-min(2, len(labels)) :]:
                relevant.add(labels[int(idx)])
        else:
            relevant = {int(face_analysis_labels[face_idx])}
        relevant_labels = tuple(sorted(relevant))
        tri_probs = {
            label: np.asarray(vertex_samples[label_to_index[label], face], dtype=np.float64)
            for label in relevant_labels
        }
        face_vertex_probs = p_vertex[face, :]

        for label in relevant_labels:
            polygon = dominance_polygon_for_label_with_sources(
                tri,
                face,
                tri_probs,
                label,
                relevant_labels,
                face_idx=face_idx,
                eps=clipping_eps,
            )
            if len(polygon) < 3:
                empty_label_polygon_count += 1
                continue
            triangles = triangulate_convex_patch_polygon_points(polygon)
            if not triangles:
                empty_label_polygon_count += 1
                continue
            if len(relevant_labels) > 1:
                clipped_parent_faces.add(face_idx)
            for triangle_points in triangles:
                coords = np.asarray([point["coord"] for point in triangle_points], dtype=np.float64)
                area = triangle_area_from_points(coords)
                bary_center = np.asarray([point["bary"] for point in triangle_points], dtype=np.float64).mean(axis=0)
                probs_all = bary_center @ face_vertex_probs
                label_probability = float(probs_all[label_to_index[int(label)]])
                total_probability = float(np.sum(probs_all))
                conditional = label_probability / total_probability if total_probability > denominator_eps else 0.0
                output_faces.append(tuple(vertex_id_for_point(point, face_idx) for point in triangle_points))
                output_labels.append(int(label))
                parent_face_ids.append(face_idx)
                parent_raw_adjacent_labels.append(int(parent_raw_labels[face_idx]))
                relevant_label_counts.append(len(relevant_labels))
                small_area_flags.append(int(area < small_area_eps))
                patch_probabilities.append(label_probability)
                patch_conditional.append(conditional)

    output_vertices_array = np.asarray(output_vertices, dtype=np.float64)
    output_faces_array = np.asarray(output_faces, dtype=np.int64)
    patch_triangles = output_vertices_array[output_faces_array]
    patch_areas = np.asarray([triangle_area_from_points(triangle) for triangle in patch_triangles], dtype=np.float64)
    conforming_argmax_labels = np.asarray(output_labels, dtype=np.int32)
    probabilities = np.asarray(patch_probabilities, dtype=np.float64)
    conditional = np.asarray(patch_conditional, dtype=np.float64)

    conforming_argmax_polydata = polydata_from_triangles(output_vertices_array, output_faces_array)
    cell_data = conforming_argmax_polydata.GetCellData()
    append_double_cell_array(cell_data, "area_mm2", patch_areas)
    append_int_cell_array(cell_data, "adjacent_label", conforming_argmax_labels)
    append_string_cell_array(
        cell_data,
        "adjacent_name",
        [(label_name_map or {}).get(int(v), str(int(v))) for v in conforming_argmax_labels],
    )
    append_int_cell_array(cell_data, "parent_face_id", np.asarray(parent_face_ids, dtype=np.int32))
    append_int_cell_array(cell_data, "parent_raw_adjacent_label", np.asarray(parent_raw_adjacent_labels, dtype=np.int32))
    append_int_cell_array(
        cell_data,
        "conforming_argmax_relevant_label_count",
        np.asarray(relevant_label_counts, dtype=np.int32),
    )
    append_double_cell_array(cell_data, "adjacent_probability", probabilities)
    append_double_cell_array(cell_data, "adjacent_probability_conditional", conditional)
    cell_data.SetActiveScalars("adjacent_label")

    import vtk  # type: ignore

    point_source_array = vtk.vtkIntArray()
    point_source_array.SetName("point_source_type")
    for source_type in vertex_source_type:
        point_source_array.InsertNextValue(int(source_type))
    conforming_argmax_polydata.GetPointData().AddArray(point_source_array)

    boundary_rows, outer_boundary_count, nonmanifold_count = boundary_edges_from_faces(
        output_vertices_array,
        output_faces_array,
        conforming_argmax_labels,
    )
    boundary_polydata = polydata_from_boundary_edges(output_vertices_array, boundary_rows)

    conforming_argmax_contact = [
        row
        for _label, row in sorted(
            summarize_contact_from_arrays(conforming_argmax_labels, patch_areas, probabilities, conditional).items()
        )
    ]
    if membership_surface_contact is None:
        membership_surface_contact = [
            row
            for _label, row in sorted(
                summarize_contact_from_arrays(
                    parent_raw_labels,
                    parent_areas,
                    np.ones_like(parent_areas, dtype=np.float64),
                    np.ones_like(parent_areas, dtype=np.float64),
                ).items()
            )
        ]
    comparison_rows = compare_conforming_argmax_contact(
        membership_surface_contact,
        conforming_argmax_contact,
        label_name_map=label_name_map,
    )
    total_area_membership_surface = float(np.sum(parent_areas))
    total_area_conforming_argmax = float(np.sum(patch_areas))
    max_delta_membership_surface = max(
        (abs(float(row["delta_ratio_conforming_argmax_minus_membership_surface"])) for row in comparison_rows),
        default=0.0,
    )
    summary = {
        "method": "surface_probability_global_edge_shared_linear_argmax_polygon_clipping",
        "num_parent_triangles": int(faces.shape[0]),
        "num_output_triangles": int(output_faces_array.shape[0]),
        "num_output_vertices": int(output_vertices_array.shape[0]),
        "num_original_vertices": int(vertices.shape[0]),
        "num_edge_split_vertices": int(edge_split_vertices),
        "num_face_internal_vertices": int(face_internal_vertices),
        "mixed_parent_face_count": int(np.count_nonzero(is_mixed)),
        "clipped_parent_face_count": int(len(clipped_parent_faces)),
        "multi_label_parent_face_count": int(np.count_nonzero(mixed_label_count > 2)),
        "empty_label_polygon_count": int(empty_label_polygon_count),
        "small_area_patch_count": int(np.count_nonzero(np.asarray(small_area_flags, dtype=np.int32))),
        "boundary_edge_count": int(len(boundary_rows)),
        "mesh_outer_boundary_edge_count": int(outer_boundary_count),
        "nonmanifold_edge_count": int(nonmanifold_count),
        "edge_split_t_mismatch_count": 0,
        "total_surface_area_membership_surface_mm2": total_area_membership_surface,
        "total_surface_area_conforming_argmax_mm2": total_area_conforming_argmax,
        "total_surface_area_delta_mm2": total_area_conforming_argmax - total_area_membership_surface,
        "max_abs_contact_ratio_delta_from_membership_surface": float(max_delta_membership_surface),
    }
    return conforming_argmax_polydata, boundary_polydata, summary, comparison_rows, boundary_rows
