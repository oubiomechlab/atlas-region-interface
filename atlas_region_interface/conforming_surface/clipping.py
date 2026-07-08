from __future__ import annotations

import numpy as np


def patch_point(coord: np.ndarray, bary: np.ndarray, prob: dict[int, float]) -> dict[str, object]:
    return {
        "coord": np.asarray(coord, dtype=np.float64),
        "bary": np.asarray(bary, dtype=np.float64),
        "prob": {int(label): float(value) for label, value in prob.items()},
    }


def patch_point_with_source(
    coord: np.ndarray,
    bary: np.ndarray,
    prob: dict[int, float],
    *,
    source_type: int,
    source_id: object,
) -> dict[str, object]:
    point = patch_point(coord, bary, prob)
    point["source_type"] = int(source_type)
    point["source_id"] = source_id
    return point


def interpolate_patch_point(p0: dict[str, object], p1: dict[str, object], t: float) -> dict[str, object]:
    t = float(np.clip(t, 0.0, 1.0))
    prob0 = p0["prob"]  # type: ignore[assignment]
    prob1 = p1["prob"]  # type: ignore[assignment]
    labels = set(prob0) | set(prob1)  # type: ignore[arg-type]
    return patch_point(
        (1.0 - t) * np.asarray(p0["coord"], dtype=np.float64) + t * np.asarray(p1["coord"], dtype=np.float64),
        (1.0 - t) * np.asarray(p0["bary"], dtype=np.float64) + t * np.asarray(p1["bary"], dtype=np.float64),
        {int(label): (1.0 - t) * float(prob0.get(label, 0.0)) + t * float(prob1.get(label, 0.0)) for label in labels},  # type: ignore[union-attr]
    )


def interpolate_patch_point_with_source(
    p0: dict[str, object],
    p1: dict[str, object],
    t: float,
    *,
    label_pair: tuple[int, int],
    face_idx: int,
    face_vertex_ids: np.ndarray,
    bary_eps: float,
) -> dict[str, object]:
    point = interpolate_patch_point(p0, p1, t)
    bary = np.asarray(point["bary"], dtype=np.float64)
    zero = np.flatnonzero(np.abs(bary) <= bary_eps)
    if zero.size == 1:
        edge_local = [idx for idx in range(3) if idx != int(zero[0])]
        edge_vertices = tuple(sorted((int(face_vertex_ids[edge_local[0]]), int(face_vertex_ids[edge_local[1]]))))
        point["source_type"] = 1
        point["source_id"] = (edge_vertices, tuple(sorted((int(label_pair[0]), int(label_pair[1])))))
    else:
        point["source_type"] = 2
        point["source_id"] = (int(face_idx), tuple(float(v) for v in np.round(bary, 12)))
    return point


def patch_signed_value(point: dict[str, object], label_a: int, label_b: int) -> float:
    prob = point["prob"]  # type: ignore[assignment]
    return float(prob.get(int(label_a), 0.0)) - float(prob.get(int(label_b), 0.0))  # type: ignore[union-attr]


def remove_duplicate_polygon_points(
    polygon: list[dict[str, object]],
    *,
    coord_eps: float,
) -> list[dict[str, object]]:
    cleaned: list[dict[str, object]] = []
    for point in polygon:
        if cleaned and np.linalg.norm(np.asarray(point["coord"]) - np.asarray(cleaned[-1]["coord"])) <= coord_eps:
            continue
        cleaned.append(point)
    if len(cleaned) > 1 and np.linalg.norm(np.asarray(cleaned[0]["coord"]) - np.asarray(cleaned[-1]["coord"])) <= coord_eps:
        cleaned.pop()
    return cleaned


def clip_polygon_by_label_dominance_with_sources(
    polygon: list[dict[str, object]],
    label_a: int,
    label_b: int,
    *,
    face_idx: int,
    face_vertex_ids: np.ndarray,
    eps: float = 1e-12,
    coord_eps: float = 1e-10,
    bary_eps: float = 1e-10,
) -> list[dict[str, object]]:
    """Clip a PatchPoint polygon and annotate new points for conforming vertex sharing."""
    if not polygon:
        return []

    clipped: list[dict[str, object]] = []
    previous = polygon[-1]
    previous_value = patch_signed_value(previous, label_a, label_b)
    previous_inside = previous_value >= -eps

    for current in polygon:
        current_value = patch_signed_value(current, label_a, label_b)
        current_inside = current_value >= -eps
        crosses = current_inside != previous_inside
        if crosses:
            denominator = previous_value - current_value
            if abs(denominator) > eps:
                t = previous_value / denominator
                clipped.append(
                    interpolate_patch_point_with_source(
                        previous,
                        current,
                        t,
                        label_pair=(int(label_a), int(label_b)),
                        face_idx=face_idx,
                        face_vertex_ids=face_vertex_ids,
                        bary_eps=bary_eps,
                    )
                )
        if current_inside:
            clipped.append(current)
        previous = current
        previous_value = current_value
        previous_inside = current_inside

    return remove_duplicate_polygon_points(clipped, coord_eps=coord_eps)


def dominance_polygon_for_label_with_sources(
    triangle_points: np.ndarray,
    face_vertex_ids: np.ndarray,
    triangle_probabilities: dict[int, np.ndarray],
    label_a: int,
    relevant_labels: tuple[int, ...] | list[int],
    *,
    face_idx: int,
    eps: float = 1e-12,
) -> list[dict[str, object]]:
    """Return a label dominance polygon with source ids for shared conforming vertices."""
    tri = np.asarray(triangle_points, dtype=np.float64)
    bary = np.eye(3, dtype=np.float64)
    polygon = [
        patch_point_with_source(
            tri[i],
            bary[i],
            {label: float(values[i]) for label, values in triangle_probabilities.items()},
            source_type=0,
            source_id=int(face_vertex_ids[i]),
        )
        for i in range(3)
    ]
    for label_b in relevant_labels:
        if int(label_b) == int(label_a):
            continue
        polygon = clip_polygon_by_label_dominance_with_sources(
            polygon,
            int(label_a),
            int(label_b),
            face_idx=face_idx,
            face_vertex_ids=face_vertex_ids,
            eps=eps,
        )
        if len(polygon) < 3:
            return []
    return polygon


def triangulate_convex_patch_polygon_points(
    polygon: list[dict[str, object]],
) -> list[tuple[dict[str, object], dict[str, object], dict[str, object]]]:
    if len(polygon) < 3:
        return []
    return [(polygon[0], polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1)]
