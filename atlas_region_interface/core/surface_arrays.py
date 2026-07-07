from __future__ import annotations

import numpy as np


def replace_array(attributes, array) -> None:
    existing = attributes.GetArray(array.GetName())
    if existing is not None:
        attributes.RemoveArray(array.GetName())
    attributes.AddArray(array)


def cell_int_values(polydata, name: str) -> np.ndarray:
    array = polydata.GetCellData().GetArray(name)
    if array is None:
        raise ValueError(f"polydata is missing {name} cell data")
    if array.GetNumberOfTuples() != polydata.GetNumberOfCells():
        raise ValueError(f"{name} tuple count does not match cell count")
    return np.asarray([int(array.GetValue(i)) for i in range(array.GetNumberOfTuples())], dtype=np.int32)


def append_int_cell_array(cell_data, name: str, values: np.ndarray) -> None:
    import vtk  # type: ignore

    array = vtk.vtkIntArray()
    array.SetName(name)
    for value in np.asarray(values, dtype=np.int64):
        array.InsertNextValue(int(value))
    replace_array(cell_data, array)


def append_double_cell_array(cell_data, name: str, values: np.ndarray) -> None:
    import vtk  # type: ignore

    array = vtk.vtkDoubleArray()
    array.SetName(name)
    for value in np.asarray(values, dtype=np.float64):
        array.InsertNextValue(float(value))
    replace_array(cell_data, array)


def append_string_cell_array(cell_data, name: str, values: list[str]) -> None:
    import vtk  # type: ignore

    array = vtk.vtkStringArray()
    array.SetName(name)
    for value in values:
        array.InsertNextValue(str(value))
    existing = cell_data.GetAbstractArray(name)
    if existing is not None:
        cell_data.RemoveArray(name)
    cell_data.AddArray(array)
