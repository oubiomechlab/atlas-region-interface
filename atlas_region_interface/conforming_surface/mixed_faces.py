from __future__ import annotations

import numpy as np

def detect_mixed_faces(
    faces: np.ndarray,
    vertex_adjacent_label: np.ndarray,
    face_area: np.ndarray,
) -> dict[str, object]:
    """Detect faces whose vertices have more than one dominant adjacent label."""
    face_vertex_labels = np.asarray(vertex_adjacent_label, dtype=np.int32)[np.asarray(faces, dtype=np.int64)]
    sorted_labels = np.sort(face_vertex_labels, axis=1)
    label_count = 1 + np.count_nonzero(sorted_labels[:, 1:] != sorted_labels[:, :-1], axis=1)
    is_mixed = label_count > 1
    min_label = sorted_labels[:, 0].astype(np.int32, copy=False)
    max_label = sorted_labels[:, -1].astype(np.int32, copy=False)
    mixed_pair_code = np.where(is_mixed, min_label.astype(np.int64) * 1000 + max_label.astype(np.int64), -1)
    areas = np.asarray(face_area, dtype=np.float64)
    total_area = float(np.sum(areas))
    mixed_area = float(np.sum(areas[is_mixed]))
    mixed_count = int(np.count_nonzero(is_mixed))
    multi_label_mixed_count = int(np.count_nonzero(label_count > 2))

    return {
        "face_vertex_adjacent_labels": face_vertex_labels,
        "is_mixed_face": is_mixed,
        "mixed_label_count": label_count.astype(np.int32, copy=False),
        "mixed_label_min": min_label,
        "mixed_label_max": max_label,
        "mixed_pair_code": mixed_pair_code.astype(np.int64, copy=False),
        "summary": {
            "method": "vertex_adjacent_label_mismatch",
            "num_triangles": int(face_vertex_labels.shape[0]),
            "total_surface_area_mm2": total_area,
            "mixed_face_count": mixed_count,
            "mixed_face_count_ratio": mixed_count / int(face_vertex_labels.shape[0]) if face_vertex_labels.size else 0.0,
            "mixed_face_area_mm2": mixed_area,
            "mixed_face_area_ratio": mixed_area / total_area if total_area > 0.0 else 0.0,
            "multi_label_mixed_face_count": multi_label_mixed_count,
            "multi_label_mixed_face_ratio": multi_label_mixed_count / mixed_count if mixed_count else 0.0,
        },
    }
