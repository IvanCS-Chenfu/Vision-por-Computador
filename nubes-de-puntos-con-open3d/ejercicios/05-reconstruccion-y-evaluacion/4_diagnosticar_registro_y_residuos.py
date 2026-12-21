#!/usr/bin/env python3
"""Evalúa residuos de registro en dos direcciones y colorea las nubes."""

from __future__ import annotations

import argparse
import copy
import csv
import os
from dataclasses import dataclass
from pathlib import Path

os.environ["EGL_PLATFORM"] = "surfaceless"

import numpy as np
import open3d as o3d


ROWS = 34
COLUMNS = 26
THRESHOLDS_M = (0.015, 0.030, 0.060)
DISPLAY_THRESHOLD_M = 0.030
SOURCE_COLOR = np.array([0.10, 0.48, 0.88])
TARGET_COLOR = np.array([0.96, 0.56, 0.14])
GOOD_COLOR = np.array([0.12, 0.66, 0.34])
WARN_COLOR = np.array([0.96, 0.69, 0.12])
BAD_COLOR = np.array([0.86, 0.20, 0.22])


@dataclass
class Case:
    name: str
    title: str
    source: o3d.geometry.PointCloud
    target: o3d.geometry.PointCloud
    transformation: np.ndarray
    ground_truth: np.ndarray


def rotation_matrix() -> np.ndarray:
    ax, ay, az = np.deg2rad([-13.0, 18.0, 22.0])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(ax), -np.sin(ax)], [0.0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0.0, np.sin(ay)], [0.0, 1.0, 0.0], [-np.sin(ay), 0.0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def create_scene() -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, np.ndarray, np.ndarray]:
    """Reproduce la escena parcial de 4.1/4.2 y devuelve la máscara compartida."""
    source_points: list[tuple[float, float, float]] = []
    shared_points: list[tuple[float, float, float]] = []
    shared_ids: list[int] = []
    shared_mask: list[bool] = []
    for row in range(ROWS):
        x = -0.48 + row * 0.029 + 0.003 * np.sin(row * 1.7)
        for column in range(COLUMNS):
            y = -0.34 + column * 0.027 + 0.002 * np.cos(column * 2.1 + row * 0.7)
            z = (
                0.07 * np.sin(4.3 * x + 1.2 * y)
                + 0.045 * np.cos(5.1 * y - 0.8 * x)
                + 0.12 * np.exp(-((x - 0.14) ** 2 + (y + 0.08) ** 2) / 0.015)
                + 0.07 * np.exp(-((x + 0.26) ** 2 + (y - 0.18) ** 2) / 0.009)
            )
            source_points.append((x, y, z))
            is_shared = x > -0.38 and y < 0.29
            shared_mask.append(is_shared)
            if is_shared:
                shared_points.append((x, y, z))
                shared_ids.append(row * COLUMNS + column)

    rotation = rotation_matrix()
    translation = np.array([0.32, -0.17, 0.23], dtype=np.float64)
    shared_array = np.asarray(shared_points, dtype=np.float64)
    ids = np.asarray(shared_ids, dtype=np.float64)
    noise = np.column_stack((
        0.00025 * np.sin(ids * 0.71),
        0.00025 * np.cos(ids * 1.13),
        0.00025 * np.sin(ids * 0.37 + 0.9),
    ))
    target_points = (shared_array + noise) @ rotation.T + translation
    distractors = []
    for row in range(10):
        for column in range(7):
            x = -0.40 + row * 0.04
            y = 0.38 + column * 0.035
            z = 0.08 + 0.05 * np.sin(row * 0.8) * np.cos(column * 0.7)
            distractors.append((x, y, z))
    target_points = np.vstack((target_points, np.asarray(distractors) @ rotation.T + translation))

    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(source_points)))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_points))
    source.paint_uniform_color(SOURCE_COLOR)
    target.paint_uniform_color(TARGET_COLOR)
    ground_truth = np.eye(4, dtype=np.float64)
    ground_truth[:3, :3] = rotation
    ground_truth[:3, 3] = translation
    return source, target, ground_truth, np.asarray(shared_mask, dtype=bool)


def make_cases() -> list[Case]:
    source, target, ground_truth, shared_mask = create_scene()
    good_source = copy.deepcopy(source)
    good_source.transform(ground_truth)
    bad_source = copy.deepcopy(source)
    source_points = np.asarray(source.points)
    partial_ids = np.flatnonzero(
        shared_mask
        & (source_points[:, 0] >= -0.10)
        & (source_points[:, 0] <= 0.14)
        & (source_points[:, 1] >= -0.12)
        & (source_points[:, 1] <= 0.10)
    )
    partial = source.select_by_index(partial_ids.tolist())
    partial.transform(ground_truth)
    return [
        Case("alineacion_buena", "Alineación correcta", good_source, target,
             ground_truth.copy(), ground_truth),
        Case("inicio_malo", "Inicialización incorrecta", bad_source, target,
             np.eye(4), ground_truth),
        Case("poco_solapamiento", "Solapamiento limitado", partial, target,
             ground_truth.copy(), ground_truth),
    ]


def pose_error(transform: np.ndarray, ground_truth: np.ndarray) -> tuple[float, float]:
    delta = np.linalg.inv(ground_truth) @ transform
    cosine = np.clip((np.trace(delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.rad2deg(np.arccos(cosine)))
    translation = float(np.linalg.norm(delta[:3, 3]))
    return angle, translation


def summarize_direction(
    query: o3d.geometry.PointCloud,
    reference: o3d.geometry.PointCloud,
    threshold: float,
) -> tuple[int, float, float | None, np.ndarray]:
    result = o3d.pipelines.registration.evaluate_registration(
        query, reference, threshold, np.eye(4)
    )
    distances = np.asarray(query.compute_point_cloud_distance(reference), dtype=np.float64)
    count = len(result.correspondence_set)
    rmse = float(result.inlier_rmse) if count else None
    return count, float(result.fitness), rmse, distances


def write_outputs(cases: list[Case], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "4_metricas_diagnostico.csv"
    residuals_path = output / "4_residuos_por_punto.csv"
    metric_fields = (
        "caso", "umbral_m", "direccion", "puntos_consultados", "puntos_referencia",
        "correspondencias", "cobertura", "rmse_inliers_m", "mediana_residuo_m",
        "p90_residuo_m", "error_rotacion_deg", "error_traslacion_m",
    )
    with metrics_path.open("w", encoding="utf-8", newline="") as metrics_file, residuals_path.open(
        "w", encoding="utf-8", newline=""
    ) as residual_file:
        metric_writer = csv.DictWriter(metrics_file, fieldnames=metric_fields, lineterminator="\n")
        residual_writer = csv.writer(residual_file, lineterminator="\n")
        metric_writer.writeheader()
        residual_writer.writerow(("caso", "direccion", "indice_punto", "residuo_m", "inlier_umbral_030_m"))

        for case in cases:
            pose_angle, pose_translation = pose_error(case.transformation, case.ground_truth)
            directions = (
                ("origen_a_destino", case.source, case.target),
                ("destino_a_origen", case.target, case.source),
            )
            for direction, query, reference in directions:
                for threshold in THRESHOLDS_M:
                    count, coverage, rmse, distances = summarize_direction(query, reference, threshold)
                    metric_writer.writerow({
                        "caso": case.name,
                        "umbral_m": f"{threshold:.3f}",
                        "direccion": direction,
                        "puntos_consultados": len(query.points),
                        "puntos_referencia": len(reference.points),
                        "correspondencias": count,
                        "cobertura": f"{coverage:.8f}",
                        "rmse_inliers_m": "" if rmse is None else f"{rmse:.8f}",
                        "mediana_residuo_m": f"{np.median(distances):.8f}",
                        "p90_residuo_m": f"{np.percentile(distances, 90):.8f}",
                        "error_rotacion_deg": f"{pose_angle:.8f}",
                        "error_traslacion_m": f"{pose_translation:.8f}",
                    })
                    if np.isclose(threshold, DISPLAY_THRESHOLD_M):
                        inlier = distances < threshold
                        for point_index, (distance, is_inlier) in enumerate(zip(distances, inlier)):
                            residual_writer.writerow((case.name, direction, point_index,
                                                      f"{distance:.8f}", int(is_inlier)))

            residual_cloud = copy.deepcopy(case.source)
            distances = np.asarray(residual_cloud.compute_point_cloud_distance(case.target))
            colors = np.tile(BAD_COLOR, (len(distances), 1))
            colors[distances <= DISPLAY_THRESHOLD_M * 0.5] = GOOD_COLOR
            colors[(distances > DISPLAY_THRESHOLD_M * 0.5) &
                   (distances < DISPLAY_THRESHOLD_M)] = WARN_COLOR
            residual_cloud.colors = o3d.utility.Vector3dVector(colors)
            o3d.io.write_point_cloud(
                str(output / f"4_origen_residuos_{case.name}.ply"), residual_cloud,
                write_ascii=True,
            )


def render_figure(cases: list[Case], output_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from open3d.visualization import rendering

    all_points = [np.asarray(case.target.points) for case in cases]
    all_points.extend(np.asarray(case.source.points) for case in cases)
    points = np.vstack(all_points)
    center = (points.min(axis=0) + points.max(axis=0)) * 0.5
    extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
    direction = np.array([1.5, -3.2, 2.2], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eye = center + direction * extent * 2.2
    panels = []
    for case in cases:
        target = copy.deepcopy(case.target)
        target.paint_uniform_color([0.39, 0.46, 0.56])
        source = copy.deepcopy(case.source)
        distances = np.asarray(source.compute_point_cloud_distance(target))
        colors = np.tile(BAD_COLOR, (len(distances), 1))
        colors[distances <= DISPLAY_THRESHOLD_M * 0.5] = GOOD_COLOR
        colors[(distances > DISPLAY_THRESHOLD_M * 0.5) &
               (distances < DISPLAY_THRESHOLD_M)] = WARN_COLOR
        source.colors = o3d.utility.Vector3dVector(colors)
        renderer = rendering.OffscreenRenderer(500, 330)
        renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])
        for name, cloud, size in (("target", target, 4.0), ("source", source, 6.0)):
            material = rendering.MaterialRecord()
            material.shader = "defaultUnlit"
            material.point_size = size
            renderer.scene.add_geometry(name, cloud, material)
        renderer.setup_camera(45.0, center, eye, [0.0, 0.0, 1.0])
        panels.append(Image.fromarray(np.asarray(renderer.render_to_image())).convert("RGB"))
        del renderer

    margin, gap, title_height, footer = 24, 18, 42, 62
    panel_width, panel_height = 500, 330
    canvas = Image.new(
        "RGB", (margin * 2 + panel_width * 3 + gap * 2,
                margin * 2 + title_height + panel_height + footer), "white"
    )
    draw = ImageDraw.Draw(canvas)
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )
    font_path = next((path for path in candidates if Path(path).exists()), None)
    title_font = ImageFont.truetype(font_path, 18) if font_path else ImageFont.load_default()
    legend_font = ImageFont.truetype(font_path, 15) if font_path else ImageFont.load_default()
    for index, (case, panel) in enumerate(zip(cases, panels)):
        x = margin + index * (panel_width + gap)
        y = margin
        draw.text((x, y), case.title, fill="#172033", font=title_font)
        canvas.paste(panel, (x, y + title_height))
    base_y = margin + title_height + panel_height + 12
    draw.text((margin, base_y),
              "Residuos dirigidos origen→destino · τ = 0,030 m · verde: ≤ τ/2 · amarillo: ≤ τ · rojo: > τ",
              fill="#344054", font=legend_font)
    draw.text((margin, base_y + 24),
              "La cobertura se mide también destino→origen: una captura pequeña puede encajar bien y cubrir poco.",
              fill="#526174", font=legend_font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("salidas-diagnostico"))
    parser.add_argument("--figura", type=Path, default=None)
    args = parser.parse_args()
    cases = make_cases()
    write_outputs(cases, args.salida)
    if args.figura:
        render_figure(cases, args.figura)
    nominal = THRESHOLDS_M[1]
    for case in cases:
        aligned = case.source
        source_result = o3d.pipelines.registration.evaluate_registration(
            aligned, case.target, nominal, np.eye(4)
        )
        reverse_result = o3d.pipelines.registration.evaluate_registration(
            case.target, aligned, nominal, np.eye(4)
        )
        rmse = "n/d" if not len(source_result.correspondence_set) else f"{source_result.inlier_rmse:.5f}"
        print(f"{case.name}: origen→destino {source_result.fitness:.3f} "
              f"({len(source_result.correspondence_set)} correspondencias), "
              f"destino→origen {reverse_result.fitness:.3f}; RMSE origen→destino {rmse} m")
    print(f"Salidas: {args.salida}")


if __name__ == "__main__":
    main()
