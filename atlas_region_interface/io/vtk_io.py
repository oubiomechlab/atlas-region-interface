from __future__ import annotations

from pathlib import Path

import numpy as np

CoordinateTransform = tuple[np.ndarray, np.ndarray]


def polydata_from_triangles(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    point_values: np.ndarray | None = None,
    point_data_name: str = "point_value",
):
    """Convert triangle arrays to vtkPolyData."""
    import vtk  # type: ignore

    points = vtk.vtkPoints()
    points.SetNumberOfPoints(int(vertices.shape[0]))
    for point_id, point in enumerate(np.asarray(vertices, dtype=np.float64)):
        points.SetPoint(point_id, float(point[0]), float(point[1]), float(point[2]))

    polys = vtk.vtkCellArray()
    for face in np.asarray(faces, dtype=np.int64):
        triangle = vtk.vtkTriangle()
        triangle.GetPointIds().SetId(0, int(face[0]))
        triangle.GetPointIds().SetId(1, int(face[1]))
        triangle.GetPointIds().SetId(2, int(face[2]))
        polys.InsertNextCell(triangle)

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(polys)

    if point_values is not None:
        values = vtk.vtkDoubleArray()
        values.SetName(point_data_name)
        for value in np.asarray(point_values, dtype=np.float64):
            values.InsertNextValue(float(value))
        polydata.GetPointData().AddArray(values)
        polydata.GetPointData().SetActiveScalars(point_data_name)

    return polydata


def transformed_polydata_points(polydata, coordinate_transform: CoordinateTransform):
    """Return a copy of polydata with point coordinates transformed."""
    import vtk  # type: ignore

    matrix, offset = coordinate_transform
    transform_matrix = np.asarray(matrix, dtype=np.float64)
    transform_offset = np.asarray(offset, dtype=np.float64)
    if transform_matrix.shape != (3, 3):
        raise ValueError(f"coordinate transform matrix must have shape (3, 3): {transform_matrix.shape}")
    if transform_offset.shape != (3,):
        raise ValueError(f"coordinate transform offset must have shape (3,): {transform_offset.shape}")

    out = vtk.vtkPolyData()
    out.DeepCopy(polydata)

    points = vtk.vtkPoints()
    point_count = out.GetNumberOfPoints()
    points.SetNumberOfPoints(point_count)
    for point_id in range(point_count):
        point = np.asarray(out.GetPoint(point_id), dtype=np.float64)
        transformed = point @ transform_matrix + transform_offset
        points.SetPoint(point_id, float(transformed[0]), float(transformed[1]), float(transformed[2]))
    out.SetPoints(points)
    return out


def polydata_with_point_data_arrays(polydata, arrays: dict[str, np.ndarray]):
    """Return a copy of polydata with additional scalar point arrays."""
    import vtk  # type: ignore

    out = vtk.vtkPolyData()
    out.DeepCopy(polydata)
    point_data = out.GetPointData()
    point_count = out.GetNumberOfPoints()
    for name, values in arrays.items():
        values_array = np.asarray(values, dtype=np.float64)
        if values_array.shape != (point_count,):
            raise ValueError(f"{name} point data shape {values_array.shape} does not match point count {point_count}")
        existing = point_data.GetArray(name)
        if existing is not None:
            point_data.RemoveArray(name)
        array = vtk.vtkDoubleArray()
        array.SetName(str(name))
        for value in values_array:
            array.InsertNextValue(float(value))
        point_data.AddArray(array)
    return out


def coordinate_transform_from_nrrd_header(
    header: dict,
    spacing: tuple[float, float, float],
) -> tuple[CoordinateTransform | None, dict[str, object]]:
    """Return the local index-spacing to NRRD physical-space transform."""
    space_directions = header.get("space directions")
    if space_directions is None:
        return None, {
            "kind": "local_index_spacing",
            "space": header.get("space"),
            "reason": "missing_space_directions",
        }

    directions = np.asarray(space_directions, dtype=np.float64)
    spacing_arr = np.asarray(spacing, dtype=np.float64)
    if directions.shape != (3, 3) or spacing_arr.shape != (3,):
        raise ValueError(f"Unsupported NRRD space directions shape for VTP export: {directions.shape}")
    if not np.all(np.isfinite(directions)) or not np.all(np.isfinite(spacing_arr)):
        raise ValueError("NRRD space directions and spacing must be finite for VTP export")
    if np.any(spacing_arr <= 0.0):
        raise ValueError(f"Spacing must be positive for VTP export: {tuple(spacing_arr)}")

    origin = np.asarray(header.get("space origin", np.zeros(3)), dtype=np.float64)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError(f"Unsupported NRRD space origin for VTP export: {origin}")

    matrix = directions / spacing_arr[:, np.newaxis]
    metadata = {
        "kind": "nrrd_physical_space",
        "space": header.get("space"),
        "space_directions": directions.tolist(),
        "space_origin": origin.tolist(),
        "pseudo_to_physical_matrix": matrix.tolist(),
    }
    return (matrix, origin), metadata


def coordinate_transform_from_nrrd_file(
    nrrd_path: Path,
    spacing: tuple[float, float, float],
) -> tuple[CoordinateTransform | None, dict[str, object]]:
    """Return the VTP coordinate transform recorded by an input NRRD file."""
    if not nrrd_path.exists():
        return None, {
            "kind": "local_index_spacing",
            "reason": "nrrd_header_unavailable",
        }

    import nrrd

    return coordinate_transform_from_nrrd_header(nrrd.read_header(str(nrrd_path)), spacing)


def extract_membership_surface(
    p_target: np.ndarray,
    *,
    h_iso: float,
    iso_origin_mm: tuple[float, float, float],
):
    """Extract the p=0.5 membership isosurface as vtkPolyData."""
    from skimage import measure

    values = np.asarray(p_target, dtype=np.float32)
    level = 0.5
    if values.size == 0 or float(np.min(values)) > level or float(np.max(values)) < level:
        raise ValueError("p_target does not contain the p=0.5 isosurface")

    vertices, faces, _normals, _values = measure.marching_cubes(
        values,
        level=level,
        spacing=(float(h_iso), float(h_iso), float(h_iso)),
    )
    origin = np.asarray(iso_origin_mm, dtype=np.float64)
    vertices = vertices + origin[np.newaxis, :]
    return polydata_from_triangles(vertices, faces)


def write_polydata_vtp(
    polydata,
    path: Path,
    *,
    coordinate_transform: CoordinateTransform | None = None,
) -> None:
    """Write vtkPolyData as compressed binary VTP."""
    import vtk  # type: ignore

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    output_polydata = (
        transformed_polydata_points(polydata, coordinate_transform)
        if coordinate_transform is not None
        else polydata
    )
    writer.SetInputData(output_polydata)
    writer.SetDataModeToBinary()
    writer.SetCompressorTypeToZLib()
    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write VTP: {path}")


def write_scalar_image_vti(
    path: Path,
    data: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    origin: tuple[float, float, float],
    scalar_name: str,
) -> None:
    """Write a scalar grid as VTK XML ImageData."""
    import vtk  # type: ignore

    values = np.asarray(data, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError(f"data must be a 3D scalar grid: {values.shape}")

    image = vtk.vtkImageData()
    image.SetDimensions(int(values.shape[0]), int(values.shape[1]), int(values.shape[2]))
    image.SetSpacing(float(spacing[0]), float(spacing[1]), float(spacing[2]))
    image.SetOrigin(float(origin[0]), float(origin[1]), float(origin[2]))

    scalars = vtk.vtkFloatArray()
    scalars.SetName(scalar_name)
    scalars.SetNumberOfComponents(1)
    scalars.SetNumberOfTuples(int(values.size))
    flat = np.ravel(values, order="F")
    for idx, value in enumerate(flat):
        scalars.SetValue(idx, float(value))
    image.GetPointData().SetScalars(scalars)

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLImageDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(image)
    writer.SetDataModeToBinary()
    writer.SetCompressorTypeToZLib()
    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write VTI: {path}")


def polydata_triangle_arrays(polydata) -> tuple[np.ndarray, np.ndarray]:
    """Return point coordinates and triangular cell point ids from vtkPolyData."""
    vertices = np.zeros((polydata.GetNumberOfPoints(), 3), dtype=np.float64)
    for point_idx in range(polydata.GetNumberOfPoints()):
        vertices[point_idx, :] = np.asarray(polydata.GetPoint(point_idx), dtype=np.float64)

    faces = np.zeros((polydata.GetNumberOfCells(), 3), dtype=np.int64)
    for cell_idx in range(polydata.GetNumberOfCells()):
        cell = polydata.GetCell(cell_idx)
        point_ids = cell.GetPointIds()
        if point_ids.GetNumberOfIds() != 3:
            raise ValueError(f"cell {cell_idx} is not a triangle")
        faces[cell_idx, :] = [int(point_ids.GetId(i)) for i in range(3)]

    return vertices, faces
