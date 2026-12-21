#!/usr/bin/env python3
"""Compara filtros estadísticos, de radio y un recorte espacial de una nube."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import open3d as o3d


CLASS_NAMES = (
    "superficie_densa",
    "superficie_disparsa",
    "estructura_fina",
    "outlier_inyectado",
)
OUTLIERS_CM = (
    (-120, 30, 10), (120, -25, 70), (-100, 20, 40), (-80, -40, 10),
    (10, 40, 30), (70, 30, 20), (40, -30, 50), (110, 5, 100),
    (-20, 30, 10), (-110, -20, 80), (20, -40, 70), (95, 30, 5),
    (10, 50, 90), (60, -30, 80), (-70, 50, 70), (30, 40, 40),
    (85, 20, 40), (-85, 10, 20), (130, -40, 40), (-30, -50, 90),
    (20, -20, 110), (10, 45, 10), (75, 35, 90), (-60, 40, 30),
)
ROI_MIN = np.array([-0.55, -0.08, -0.01])
ROI_MAX = np.array([0.95, 0.08, 0.82])
INLIER_COLOR = np.array([0.10, 0.58, 0.43])
REJECTED_COLOR = np.array([0.90, 0.23, 0.20])


def create_sample_cloud() -> tuple[o3d.geometry.PointCloud, np.ndarray]:
    """Construye una pared de densidad desigual, un detalle fino y ruido aislado."""
    points_cm: list[tuple[int, int, int]] = []
    labels: list[int] = []

    # Zona densa: separación de 2 cm.
    for x_cm in range(-40, 41, 2):
        for z_cm in range(0, 81, 2):
            points_cm.append((x_cm, 0, z_cm))
            labels.append(0)

    # Continuación válida de la pared, muestreada a 10 cm.
    for x_cm in range(50, 91, 10):
        for z_cm in range(0, 81, 10):
            points_cm.append((x_cm, 0, z_cm))
            labels.append(1)

    # Estructura lineal estrecha y válida, separada de la pared.
    for z_cm in range(20, 61, 2):
        points_cm.append((-50, -6, z_cm))
        labels.append(2)

    for point in OUTLIERS_CM:
        points_cm.append(point)
        labels.append(3)

    points = np.asarray(points_cm, dtype=np.float64) / 100.0
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud, np.asarray(labels, dtype=np.int32)


def write_cloud(path: Path, cloud: o3d.geometry.PointCloud) -> None:
    if not o3d.io.write_point_cloud(str(path), cloud, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {path}")


def decision_cloud(
    cloud: o3d.geometry.PointCloud, inlier_indices: list[int]
) -> o3d.geometry.PointCloud:
    """Copia toda la nube y colorea retenidos en verde y rechazados en rojo."""
    accepted = np.zeros(len(cloud.points), dtype=bool)
    accepted[np.asarray(inlier_indices, dtype=np.int64)] = True
    colors = np.tile(REJECTED_COLOR, (len(accepted), 1))
    colors[accepted] = INLIER_COLOR
    result = copy.deepcopy(cloud)
    result.colors = o3d.utility.Vector3dVector(colors)
    return result


def count_rows(
    method: str,
    configuration: str,
    labels: np.ndarray,
    inlier_indices: list[int],
) -> list[tuple[str, str, int, int, int, int, float]]:
    accepted = np.zeros(len(labels), dtype=bool)
    accepted[np.asarray(inlier_indices, dtype=np.int64)] = True
    rows = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        class_mask = labels == class_id
        total = int(np.count_nonzero(class_mask))
        kept = int(np.count_nonzero(class_mask & accepted))
        rows.append((method, configuration, class_name, total, kept, total - kept,
                     100.0 * kept / total if total else 0.0))
    total = len(labels)
    kept = int(np.count_nonzero(accepted))
    rows.append((method, configuration, "total", total, kept, total - kept,
                 100.0 * kept / total if total else 0.0))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("salidas"))
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    cloud, labels = create_sample_cloud()
    original_path = args.salida / "2_nube_con_ruido.ply"
    write_cloud(original_path, cloud)
    results: list[tuple[str, str, o3d.geometry.PointCloud, list[int]]] = []

    for std_ratio in (1.0, 2.0):
        filtered, indices = cloud.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=std_ratio
        )
        name = f"estadistico_k20_std{std_ratio:.1f}"
        results.append((name, f"k=20; std_ratio={std_ratio:.1f}", filtered, indices))

    for radius in (0.07, 0.12):
        filtered, indices = cloud.remove_radius_outlier(nb_points=8, radius=radius)
        name = f"radio_n8_r{int(radius * 100):02d}cm"
        results.append((name, f"nb_points=8; radio={radius:.2f} m", filtered, indices))

    points = np.asarray(cloud.points)
    roi_mask = np.all(points >= ROI_MIN, axis=1) & np.all(points <= ROI_MAX, axis=1)
    roi_indices = np.flatnonzero(roi_mask).tolist()
    roi = cloud.crop(
        o3d.geometry.AxisAlignedBoundingBox(min_bound=ROI_MIN, max_bound=ROI_MAX)
    )
    results.append(("recorte_roi", "x=[-0.55,0.95]; y=[-0.08,0.08]; z=[-0.01,0.82] m",
                    roi, roi_indices))

    csv_path = args.salida / "2_metricas_filtros.csv"
    all_rows = []
    for name, configuration, filtered, indices in results:
        kept_path = args.salida / f"2_{name}_retenidos.ply"
        decision_path = args.salida / f"2_{name}_decision.ply"
        write_cloud(kept_path, filtered)
        write_cloud(decision_path, decision_cloud(cloud, indices))
        all_rows.extend(count_rows(name, configuration, labels, indices))
        counts = all_rows[-1]
        print(
            f"{name}: {counts[4]}/{counts[3]} puntos retenidos; "
            f"{counts[5]} rechazados"
        )

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        csv_file.write(
            "metodo,configuracion,clase,puntos_entrada,retenidos,rechazados,retencion_pct\n"
        )
        for row in all_rows:
            method, configuration, class_name, total, kept, rejected, retention = row
            csv_file.write(
                f'{method},"{configuration}",{class_name},{total},{kept},'
                f'{rejected},{retention:.2f}\n'
            )
    print(f"Entrada: {len(cloud.points)} puntos ({original_path.resolve()})")
    print(f"Métricas por clase: {csv_path.resolve()}")
    print("En cada archivo *_decision.ply: verde = retenido; rojo = rechazado.")


if __name__ == "__main__":
    main()
