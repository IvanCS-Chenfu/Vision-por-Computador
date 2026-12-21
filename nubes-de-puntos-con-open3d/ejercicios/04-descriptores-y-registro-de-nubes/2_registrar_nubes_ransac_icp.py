#!/usr/bin/env python3
"""Registra dos capturas parciales con RANSAC global e ICP local."""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

os.environ["EGL_PLATFORM"] = "surfaceless"

import numpy as np
import open3d as o3d


GRID_ROWS = 34
GRID_COLUMNS = 26
VOXEL_SIZE = 0.03
NORMAL_RADIUS = 0.06
FEATURE_RADIUS = 0.15
GLOBAL_DISTANCE = 0.045
EVALUATION_DISTANCE = 0.03
COARSE_ICP_DISTANCE = 0.06
FINE_ICP_DISTANCE = 0.025
MAX_ITERATIONS = 50
RANSAC_MAX_ITERATIONS = 10000
RANDOM_SEED = 0
SOURCE_COLOR = np.array([0.10, 0.48, 0.88])
TARGET_COLOR = np.array([0.96, 0.56, 0.14])


def rotation_matrix_xyz() -> np.ndarray:
    ax, ay, az = np.deg2rad([-13.0, 18.0, 22.0])
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(ax), -np.sin(ax)], [0.0, np.sin(ax), np.cos(ax)]]
    )
    ry = np.array(
        [[np.cos(ay), 0.0, np.sin(ay)], [0.0, 1.0, 0.0], [-np.sin(ay), 0.0, np.cos(ay)]]
    )
    rz = np.array(
        [[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]]
    )
    return rz @ ry @ rx


def create_scene() -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, np.ndarray]:
    """Reproduce la escena parcial de 4.1 y conserva la pose verdadera para evaluar."""
    source_points: list[tuple[float, float, float]] = []
    shared_points: list[tuple[float, float, float]] = []
    shared_ids: list[int] = []
    for row in range(GRID_ROWS):
        x = -0.48 + row * 0.029 + 0.003 * np.sin(row * 1.7)
        for column in range(GRID_COLUMNS):
            y = -0.34 + column * 0.027 + 0.002 * np.cos(column * 2.1 + row * 0.7)
            z = (
                0.07 * np.sin(4.3 * x + 1.2 * y)
                + 0.045 * np.cos(5.1 * y - 0.8 * x)
                + 0.12 * np.exp(-((x - 0.14) ** 2 + (y + 0.08) ** 2) / 0.015)
                + 0.07 * np.exp(-((x + 0.26) ** 2 + (y - 0.18) ** 2) / 0.009)
            )
            source_points.append((x, y, z))
            if x > -0.38 and y < 0.29:
                shared_points.append((x, y, z))
                shared_ids.append(row * GRID_COLUMNS + column)

    rotation = rotation_matrix_xyz()
    translation = np.array([0.32, -0.17, 0.23], dtype=np.float64)
    shared_array = np.asarray(shared_points, dtype=np.float64)
    ids = np.asarray(shared_ids, dtype=np.float64)
    noise = np.column_stack(
        (
            0.00025 * np.sin(ids * 0.71),
            0.00025 * np.cos(ids * 1.13),
            0.00025 * np.sin(ids * 0.37 + 0.9),
        )
    )
    destination_points = (shared_array + noise) @ rotation.T + translation

    distractors: list[tuple[float, float, float]] = []
    for row in range(10):
        for column in range(7):
            x = -0.40 + row * 0.04
            y = 0.38 + column * 0.035
            z = 0.08 + 0.05 * np.sin(row * 0.8) * np.cos(column * 0.7)
            distractors.append((x, y, z))
    destination_points = np.vstack(
        (destination_points, np.asarray(distractors) @ rotation.T + translation)
    )

    source = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.asarray(source_points, dtype=np.float64))
    )
    target = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.asarray(destination_points, dtype=np.float64))
    )
    source.colors = o3d.utility.Vector3dVector(np.tile(SOURCE_COLOR, (len(source.points), 1)))
    target.colors = o3d.utility.Vector3dVector(np.tile(TARGET_COLOR, (len(target.points), 1)))
    ground_truth = np.eye(4, dtype=np.float64)
    ground_truth[:3, :3] = rotation
    ground_truth[:3, 3] = translation
    return source, target, ground_truth


def orient_normals(
    cloud: o3d.geometry.PointCloud,
    radius: float,
    max_nn: int,
    direction: np.ndarray,
) -> None:
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    cloud.orient_normals_to_align_with_direction(direction)


def pose_error(estimate: np.ndarray, ground_truth: np.ndarray) -> tuple[float, float]:
    delta = np.linalg.inv(ground_truth) @ estimate
    cosine = np.clip((np.trace(delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.rad2deg(np.arccos(cosine)))
    translation = float(np.linalg.norm(delta[:3, 3]))
    return angle, translation


def evaluate_stages(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    ground_truth: np.ndarray,
    transformations: dict[str, np.ndarray],
) -> tuple[list[dict[str, float | int | str]], dict[str, o3d.pipelines.registration.RegistrationResult]]:
    registration = o3d.pipelines.registration
    rows = []
    evaluations = {}
    for name, transformation in transformations.items():
        result = registration.evaluate_registration(
            source, target, EVALUATION_DISTANCE, transformation
        )
        angle, translation = pose_error(transformation, ground_truth)
        evaluations[name] = result
        rows.append(
            {
                "etapa": name,
                "fitness": float(result.fitness),
                "inlier_rmse_m": float(result.inlier_rmse),
                "correspondencias": len(result.correspondence_set),
                "error_rotacion_deg": angle,
                "error_traslacion_m": translation,
            }
        )
    return rows, evaluations


def write_outputs(
    output_dir: Path,
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    transformations: dict[str, np.ndarray],
    rows: list[dict[str, float | int | str]],
) -> None:
    import csv

    output_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_dir / "2_nube_destino.ply"), target, write_ascii=True)
    for name, transformation in transformations.items():
        aligned = copy.deepcopy(source)
        aligned.transform(transformation)
        o3d.io.write_point_cloud(
            str(output_dir / f"2_origen_{name}.ply"), aligned, write_ascii=True
        )
    with (output_dir / "2_metricas_registro.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{value:.6f}"
                    if isinstance(value, float)
                    else value
                    for key, value in row.items()
                }
            )
    with (output_dir / "2_transformaciones.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("etapa", "fila", "m00", "m01", "m02", "m03"))
        for name, transformation in transformations.items():
            for row_index, values in enumerate(transformation):
                writer.writerow((name, row_index, *(f"{value:.8f}" for value in values)))


def render_stages(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    transformations: dict[str, np.ndarray],
    evaluations: dict[str, o3d.pipelines.registration.RegistrationResult],
    output_path: Path,
) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from open3d.visualization import rendering

    stages = (
        ("inicial", "Pose inicial"),
        ("ransac_global", "RANSAC global"),
        ("icp_p2p_fino", "ICP point-to-point"),
        ("icp_plane_fino", "ICP point-to-plane"),
    )
    panels = []
    target_points = np.asarray(target.points)
    center = target_points.mean(axis=0)
    extent = float(np.max(target_points.max(axis=0) - target_points.min(axis=0)))
    direction = np.array([1.5, -3.2, 2.0], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eye = center + direction * extent * 2.5

    for key, _ in stages:
        aligned = copy.deepcopy(source)
        aligned.transform(transformations[key])
        renderer = rendering.OffscreenRenderer(400, 310)
        renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])
        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = 4.0
        renderer.scene.add_geometry("target", target, material)
        renderer.scene.add_geometry("source", aligned, material)
        renderer.setup_camera(45.0, center, eye, [0.0, 0.0, 1.0])
        panels.append(Image.fromarray(np.asarray(renderer.render_to_image())).convert("RGB"))
        del renderer

    margin, gap, header, title_height, footer = 28, 16, 86, 40, 50
    panel_width, panel_height = 400, 310
    canvas = Image.new(
        "RGB",
        (margin * 2 + panel_width * 2 + gap, header + (title_height + panel_height) * 2 + gap + footer),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )

    def font(size: int):
        for candidate in candidates:
            if Path(candidate).exists():
                return ImageFont.truetype(candidate, size=size)
        return ImageFont.load_default()

    draw.text((margin, 14), "Del consenso global al refinamiento local", fill="#101828", font=font(25))
    draw.text((margin, 50), "Azul = origen transformado · naranja = destino · evaluación común a 0,03 m", fill="#475467", font=font(14))
    for index, ((key, title), panel) in enumerate(zip(stages, panels)):
        column, row = index % 2, index // 2
        x = margin + column * (panel_width + gap)
        y = header + row * (title_height + panel_height + gap)
        result = evaluations[key]
        draw.rounded_rectangle((x, y, x + panel_width, y + title_height + panel_height), radius=12, fill="#f8fafc", outline="#d0d5dd", width=2)
        draw.text((x + 12, y + 8), f"{title} · fitness={result.fitness:.3f} · RMSE={result.inlier_rmse:.4f} m", fill="#101828", font=font(14))
        canvas.paste(panel, (x, y + title_height))
    draw.text((margin, canvas.height - 30), "ICP necesita una inicialización cercana; un error bajo sin correspondencias no indica éxito.", fill="#475467", font=font(13))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    print(f"Figura: {output_path.resolve()} ({canvas.width} × {canvas.height})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("salidas-registro"))
    parser.add_argument("--figura", type=Path, help="genera las etapas con OffscreenRenderer")
    args = parser.parse_args()

    registration = o3d.pipelines.registration
    source, target, ground_truth = create_scene()
    voxel_source = source.voxel_down_sample(VOXEL_SIZE)
    voxel_target = target.voxel_down_sample(VOXEL_SIZE)
    source_direction = np.array([0.0, 0.0, 1.0])
    target_direction = ground_truth[:3, :3] @ source_direction
    orient_normals(voxel_source, VOXEL_SIZE * 2.0, 40, source_direction)
    orient_normals(voxel_target, VOXEL_SIZE * 2.0, 40, target_direction)
    source_feature = registration.compute_fpfh_feature(
        voxel_source,
        o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL_SIZE * 5.0, max_nn=100),
    )
    target_feature = registration.compute_fpfh_feature(
        voxel_target,
        o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL_SIZE * 5.0, max_nn=100),
    )

    o3d.utility.random.seed(RANDOM_SEED)
    global_result = registration.registration_ransac_based_on_feature_matching(
        voxel_source,
        voxel_target,
        source_feature,
        target_feature,
        True,
        GLOBAL_DISTANCE,
        registration.TransformationEstimationPointToPoint(False),
        3,
        [
            registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            registration.CorrespondenceCheckerBasedOnDistance(GLOBAL_DISTANCE),
        ],
        registration.RANSACConvergenceCriteria(RANSAC_MAX_ITERATIONS, 1.0),
    )

    initial = np.eye(4, dtype=np.float64)
    bad_icp = registration.registration_icp(
        source,
        target,
        EVALUATION_DISTANCE,
        initial,
        registration.TransformationEstimationPointToPoint(),
        registration.ICPConvergenceCriteria(max_iteration=MAX_ITERATIONS),
    )

    coarse_criteria = registration.ICPConvergenceCriteria(max_iteration=MAX_ITERATIONS)
    point_to_point_coarse = registration.registration_icp(
        voxel_source,
        voxel_target,
        COARSE_ICP_DISTANCE,
        global_result.transformation,
        registration.TransformationEstimationPointToPoint(),
        coarse_criteria,
    )
    point_to_point_fine = registration.registration_icp(
        source,
        target,
        FINE_ICP_DISTANCE,
        point_to_point_coarse.transformation,
        registration.TransformationEstimationPointToPoint(),
        coarse_criteria,
    )

    orient_normals(target, NORMAL_RADIUS, 30, target_direction)
    point_to_plane_coarse = registration.registration_icp(
        voxel_source,
        voxel_target,
        COARSE_ICP_DISTANCE,
        global_result.transformation,
        registration.TransformationEstimationPointToPlane(),
        coarse_criteria,
    )
    point_to_plane_fine = registration.registration_icp(
        source,
        target,
        FINE_ICP_DISTANCE,
        point_to_plane_coarse.transformation,
        registration.TransformationEstimationPointToPlane(),
        coarse_criteria,
    )

    transformations = {
        "inicial": initial,
        "icp_mala_inicial": bad_icp.transformation,
        "ransac_global": global_result.transformation,
        "icp_p2p_grueso": point_to_point_coarse.transformation,
        "icp_p2p_fino": point_to_point_fine.transformation,
        "icp_plane_grueso": point_to_plane_coarse.transformation,
        "icp_plane_fino": point_to_plane_fine.transformation,
    }
    rows, evaluations = evaluate_stages(source, target, ground_truth, transformations)
    write_outputs(args.salida, source, target, transformations, rows)
    for row in rows:
        print(
            f"{row['etapa']}: fitness={row['fitness']:.3f}; "
            f"RMSE={row['inlier_rmse_m']:.5f} m; "
            f"correspondencias={row['correspondencias']}; "
            f"error pose={row['error_rotacion_deg']:.3f}° / "
            f"{row['error_traslacion_m']:.5f} m"
        )
    if args.figura:
        render_stages(source, target, transformations, evaluations, args.figura)


if __name__ == "__main__":
    main()
