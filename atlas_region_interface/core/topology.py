from __future__ import annotations

import numpy as np


def boundary_edges_from_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
) -> tuple[list[dict[str, object]], int, int]:
    """Return label-interface boundary edges from a conforming triangular patch mesh."""
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for face_idx, face in enumerate(np.asarray(faces, dtype=np.int64)):
        for u, v in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge_to_faces.setdefault(tuple(sorted((int(u), int(v)))), []).append(face_idx)

    boundary_rows: list[dict[str, object]] = []
    outer_boundary_count = 0
    nonmanifold_count = 0
    for edge, incident in sorted(edge_to_faces.items()):
        if len(incident) == 1:
            outer_boundary_count += 1
            continue
        if len(incident) > 2:
            nonmanifold_count += 1
            continue
        face_a, face_b = incident
        label_a = int(labels[face_a])
        label_b = int(labels[face_b])
        if label_a == label_b:
            continue
        p0 = np.asarray(vertices[edge[0]], dtype=np.float64)
        p1 = np.asarray(vertices[edge[1]], dtype=np.float64)
        boundary_rows.append(
            {
                "edge_vertex_0": int(edge[0]),
                "edge_vertex_1": int(edge[1]),
                "label_a": min(label_a, label_b),
                "label_b": max(label_a, label_b),
                "edge_length_mm": float(np.linalg.norm(p1 - p0)),
                "face_a": int(face_a),
                "face_b": int(face_b),
            }
        )
    return boundary_rows, outer_boundary_count, nonmanifold_count


def polydata_from_boundary_edges(vertices: np.ndarray, boundary_rows: list[dict[str, object]]):
    """Create a VTK polyline PolyData for boundary-edge visualization."""
    import vtk  # type: ignore

    points = vtk.vtkPoints()
    point_id_by_vertex: dict[int, int] = {}
    for row in boundary_rows:
        for key in ("edge_vertex_0", "edge_vertex_1"):
            vertex_id = int(row[key])
            if vertex_id not in point_id_by_vertex:
                point_id_by_vertex[vertex_id] = points.GetNumberOfPoints()
                coord = np.asarray(vertices[vertex_id], dtype=np.float64)
                points.InsertNextPoint(float(coord[0]), float(coord[1]), float(coord[2]))

    lines = vtk.vtkCellArray()
    label_a_array = vtk.vtkIntArray()
    label_a_array.SetName("label_a")
    label_b_array = vtk.vtkIntArray()
    label_b_array.SetName("label_b")
    length_array = vtk.vtkDoubleArray()
    length_array.SetName("edge_length_mm")
    for row in boundary_rows:
        line = vtk.vtkLine()
        line.GetPointIds().SetId(0, point_id_by_vertex[int(row["edge_vertex_0"])])
        line.GetPointIds().SetId(1, point_id_by_vertex[int(row["edge_vertex_1"])])
        lines.InsertNextCell(line)
        label_a_array.InsertNextValue(int(row["label_a"]))
        label_b_array.InsertNextValue(int(row["label_b"]))
        length_array.InsertNextValue(float(row["edge_length_mm"]))

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetLines(lines)
    polydata.GetCellData().AddArray(label_a_array)
    polydata.GetCellData().AddArray(label_b_array)
    polydata.GetCellData().AddArray(length_array)
    return polydata
