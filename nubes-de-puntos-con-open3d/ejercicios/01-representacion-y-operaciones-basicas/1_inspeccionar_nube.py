#!/usr/bin/env python3
"""Genera una nube sintética y compara qué atributos conserva PLY y XYZ."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


LATITUDE_STEPS = 10
LONGITUDE_STEPS = 20


def create_sample_cloud() -> o3d.geometry.PointCloud:
    """Muestrea una esfera unitaria con colores y normales conocidos."""
    points = [[0.0, 0.0, -1.0]]

    for latitude_index in range(1, LATITUDE_STEPS):
        latitude = -np.pi / 2 + np.pi * latitude_index / LATITUDE_STEPS
        for longitude_index in range(LONGITUDE_STEPS):
            longitude = 2 * np.pi * longitude_index / LONGITUDE_STEPS
            points.append(
                [
                    np.cos(latitude) * np.cos(longitude),
                    np.cos(latitude) * np.sin(longitude),
                    np.sin(latitude),
                ]
            )

    points.append([0.0, 0.0, 1.0])
    points_array = np.asarray(points, dtype=np.float64)

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points_array)
    cloud.normals = o3d.utility.Vector3dVector(points_array.copy())
    cloud.colors = o3d.utility.Vector3dVector((points_array + 1.0) / 2.0)
    return cloud


def max_vector_error(expected: np.ndarray, actual: np.ndarray) -> float:
    if expected.shape != actual.shape:
        raise ValueError(f"Dimensiones distintas: {expected.shape} y {actual.shape}")
    if expected.size == 0:
        return 0.0
    return float(np.max(np.linalg.norm(expected - actual, axis=1)))


def inspect_cloud(label: str, cloud: o3d.geometry.PointCloud) -> None:
    points = np.asarray(cloud.points)
    print(
        f"{label}: puntos={len(points)}, colores={cloud.has_colors()}, "
        f"normales={cloud.has_normals()}"
    )
    if len(points):
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        print(f"  límites XYZ: mínimo={minimum}, máximo={maximum}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("salidas"),
        help="carpeta donde escribir los archivos de ejemplo (por defecto: salidas)",
    )
    parser.add_argument(
        "--visualizar",
        action="store_true",
        help="abrir el visor y dibujar las normales",
    )
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    original = create_sample_cloud()
    source_points = np.asarray(original.points)
    ply_path = args.salida / "1_nube_con_atributos.ply"
    xyz_path = args.salida / "1_nube_solo_coordenadas.xyz"

    if not o3d.io.write_point_cloud(str(ply_path), original, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {ply_path}")
    if not o3d.io.write_point_cloud(str(xyz_path), original, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {xyz_path}")

    ply_cloud = o3d.io.read_point_cloud(str(ply_path), print_progress=False)
    xyz_cloud = o3d.io.read_point_cloud(str(xyz_path), print_progress=False)
    inspect_cloud("Original", original)
    inspect_cloud("PLY recargado", ply_cloud)
    inspect_cloud("XYZ recargado", xyz_cloud)

    if len(ply_cloud.points) != len(source_points) or not ply_cloud.has_colors():
        raise RuntimeError("PLY no conservó la cantidad de puntos o sus colores")
    if not ply_cloud.has_normals():
        raise RuntimeError("PLY no conservó las normales")
    if len(xyz_cloud.points) != len(source_points):
        raise RuntimeError("XYZ no conservó la cantidad de puntos")
    if xyz_cloud.has_colors() or xyz_cloud.has_normals():
        raise RuntimeError("XYZ no debería contener colores ni normales en este ejemplo")

    point_error = max_vector_error(source_points, np.asarray(ply_cloud.points))
    xyz_point_error = max_vector_error(source_points, np.asarray(xyz_cloud.points))
    color_error = max_vector_error(
        np.asarray(original.colors), np.asarray(ply_cloud.colors)
    )
    normal_error = max_vector_error(
        np.asarray(original.normals), np.asarray(ply_cloud.normals)
    )
    print(
        "Errores máximos tras recargar PLY: "
        f"puntos={point_error:.3g}, colores={color_error:.3g}, "
        f"normales={normal_error:.3g}"
    )
    print(f"Error máximo de coordenadas tras recargar XYZ: {xyz_point_error:.3g}")

    if (
        point_error > 1e-6
        or xyz_point_error > 1e-6
        or color_error > (1.0 / 255.0 + 1e-6)
    ):
        raise RuntimeError("La conversión PLY superó la tolerancia esperada")
    if normal_error > 1e-6:
        raise RuntimeError("Las normales PLY superaron la tolerancia esperada")

    print(f"Archivos escritos en: {args.salida.resolve()}")
    if args.visualizar:
        o3d.visualization.draw_geometries(
            [ply_cloud],
            window_name="Nube sintética: color y normales",
            point_show_normal=True,
        )


if __name__ == "__main__":
    main()
