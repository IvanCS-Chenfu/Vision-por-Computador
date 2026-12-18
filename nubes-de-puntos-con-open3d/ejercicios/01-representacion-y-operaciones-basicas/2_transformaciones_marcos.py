#!/usr/bin/env python3
"""Demuestra composición e inversión de transformaciones entre tres marcos."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


POINTS_C = np.array(
    [
        [0.20, 0.10, 0.30],
        [0.80, 0.10, 0.30],
        [0.20, 0.55, 0.30],
        [0.20, 0.10, 0.85],
        [0.72, 0.38, 0.62],
    ],
    dtype=np.float64,
)
COLORS = np.array(
    [[0.15 + 0.14 * i, 0.25 + 0.08 * i, 0.85 - 0.12 * i] for i in range(5)],
    dtype=np.float64,
)


def make_rigid_transform(
    axis: np.ndarray, angle_radians: float, translation: np.ndarray
) -> np.ndarray:
    """Construye una transformación rígida 4x4 con vectores columna."""
    axis = axis / np.linalg.norm(axis)
    rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle_radians)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    points_h = np.column_stack((points, np.ones(len(points))))
    return (transform @ points_h.T).T[:, :3]


def make_cloud(points: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.copy())
    cloud.colors = o3d.utility.Vector3dVector(COLORS.copy())
    return cloud


def max_point_error(expected: np.ndarray, actual: np.ndarray) -> float:
    if expected.shape != actual.shape:
        raise ValueError(f"Dimensiones distintas: {expected.shape} y {actual.shape}")
    return float(np.max(np.linalg.norm(expected - actual, axis=1)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("salidas"),
        help="carpeta para las nubes y la matriz generadas",
    )
    parser.add_argument(
        "--visualizar",
        action="store_true",
        help="mostrar la nube en A y los marcos A y C en el visor",
    )
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    # Convención: mano derecha, metros y vectores columna. T_AB lleva B a A.
    transform_ab = make_rigid_transform(
        np.array([1.0, 0.0, 0.0]), -np.pi / 2.0, np.array([1.0, 0.5, 0.2])
    )
    transform_bc = make_rigid_transform(
        np.array([0.0, 0.0, 1.0]), np.pi / 2.0, np.array([0.4, 0.1, 0.2])
    )
    transform_ac = transform_ab @ transform_bc

    cloud_local = make_cloud(POINTS_C)
    cloud_sequential = make_cloud(POINTS_C)
    cloud_sequential.transform(transform_bc)
    cloud_sequential.transform(transform_ab)
    cloud_composed = make_cloud(POINTS_C)
    cloud_composed.transform(transform_ac)

    sequential_points = np.asarray(cloud_sequential.points)
    composed_points = np.asarray(cloud_composed.points)
    composition_error = max_point_error(sequential_points, composed_points)

    cloud_recovered = make_cloud(composed_points)
    cloud_recovered.transform(np.linalg.inv(transform_ac))
    recovered_points = np.asarray(cloud_recovered.points)
    inverse_error = max_point_error(POINTS_C, recovered_points)

    wrong_order_points = transform_points(transform_bc @ transform_ab, POINTS_C)
    order_difference = max_point_error(composed_points, wrong_order_points)
    rotation = transform_ac[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12):
        raise RuntimeError("La parte rotacional no es ortonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-12):
        raise RuntimeError("La parte rotacional no conserva la orientación")
    if composition_error > 1e-12 or inverse_error > 1e-12:
        raise RuntimeError("La composición o la inversión no recuperó los puntos")
    if order_difference < 0.1:
        raise RuntimeError("El ejemplo no distingue el orden de composición")

    point_c = POINTS_C[0]
    point_b = transform_points(transform_bc, point_c[None, :])[0]
    point_a = transform_points(transform_ab, point_b[None, :])[0]
    print("Convención: mano derecha, metros, vectores columna")
    print("T_AB: convierte coordenadas B -> A\n", transform_ab)
    print("T_BC: convierte coordenadas C -> B\n", transform_bc)
    print("T_AC = T_AB @ T_BC: convierte coordenadas C -> A\n", transform_ac)
    print(f"Punto de prueba: p_C={point_c}, p_B={point_b}, p_A={point_a}")
    print(f"Error máximo composición/secuencia: {composition_error:.3g} m")
    print(f"Error máximo al aplicar la inversa: {inverse_error:.3g} m")
    print(f"Diferencia al invertir el orden: {order_difference:.6g} m")

    local_path = args.salida / "2_nube_marco_C.ply"
    global_path = args.salida / "2_nube_marco_A.ply"
    matrix_path = args.salida / "2_transformacion_T_AC.txt"
    if not o3d.io.write_point_cloud(str(local_path), cloud_local, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {local_path}")
    if not o3d.io.write_point_cloud(str(global_path), cloud_composed, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {global_path}")
    np.savetxt(matrix_path, transform_ac, fmt="%.12f")
    print(f"Nube en C: {local_path.resolve()}")
    print(f"Nube transformada a A: {global_path.resolve()}")
    print(f"Matriz T_AC: {matrix_path.resolve()}")

    if args.visualizar:
        frame_a = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.35)
        frame_c_in_a = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.30)
        frame_c_in_a.transform(transform_ac)
        o3d.visualization.draw_geometries(
            [cloud_composed, frame_a, frame_c_in_a],
            window_name="Nube expresada en A y marco C transformado a A",
        )


if __name__ == "__main__":
    main()
