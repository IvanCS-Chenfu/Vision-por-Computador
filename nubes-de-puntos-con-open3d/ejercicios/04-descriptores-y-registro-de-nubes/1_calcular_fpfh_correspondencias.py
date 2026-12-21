#!/usr/bin/env python3
"""Calcula descriptores FPFH y compara correspondencias antes/después de filtrar."""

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
NORMAL_RADIUS = 0.09
FEATURE_RADIUS = 0.18
MAX_NORMAL_NEIGHBORS = 40
MAX_FEATURE_NEIGHBORS = 100
RATIO_LIMIT = 0.8
DISPLAY_OFFSET = np.array([1.45, 0.0, 0.0])
TRUE_COLOR = np.array([0.08, 0.62, 0.38])
FALSE_COLOR = np.array([0.89, 0.25, 0.20])
REJECTED_COLOR = np.array([0.66, 0.69, 0.73])
SOURCE_COLOR = np.array([0.50, 0.56, 0.65])
TARGET_COLOR = np.array([0.25, 0.48, 0.78])


def rotation_matrix_xyz() -> np.ndarray:
    """Pose sintética conocida; se usa para formar la captura y evaluar matches."""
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


def create_scene() -> tuple[o3d.geometry.PointCloud, np.ndarray, o3d.geometry.PointCloud, np.ndarray, np.ndarray]:
    """Crea una superficie irregular compartida parcialmente y distractores."""
    source_points: list[tuple[float, float, float]] = []
    source_ids: list[int] = []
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
            source_ids.append(row * GRID_COLUMNS + column)

    source_array = np.asarray(source_points, dtype=np.float64)
    ids_array = np.asarray(source_ids, dtype=np.int32)
    shared = (source_array[:, 0] > -0.38) & (source_array[:, 1] < 0.29)
    shared_points = source_array[shared]
    shared_ids = ids_array[shared]

    clutter_points: list[tuple[float, float, float]] = []
    for row in range(10):
        for column in range(7):
            x = -0.40 + row * 0.04
            y = 0.38 + column * 0.035
            z = 0.08 + 0.05 * np.sin(row * 0.8) * np.cos(column * 0.7)
            clutter_points.append((x, y, z))

    clutter = np.asarray(clutter_points, dtype=np.float64)
    rotation = rotation_matrix_xyz()
    translation = np.array([0.32, -0.17, 0.23], dtype=np.float64)
    indices = shared_ids.astype(np.float64)
    # Pequeño ruido determinista independiente de la pose para emular otra captura.
    noise = np.column_stack(
        (
            0.00025 * np.sin(indices * 0.71),
            0.00025 * np.cos(indices * 1.13),
            0.00025 * np.sin(indices * 0.37 + 0.9),
        )
    )
    target_shared = (shared_points + noise) @ rotation.T + translation
    target_clutter = clutter @ rotation.T + translation
    target_array = np.vstack((target_shared, target_clutter))
    target_ids = np.concatenate((shared_ids, np.full(len(clutter), -1, dtype=np.int32)))

    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source_array))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_array))
    source.colors = o3d.utility.Vector3dVector(np.tile(SOURCE_COLOR, (len(source_array), 1)))
    target.colors = o3d.utility.Vector3dVector(np.tile(TARGET_COLOR, (len(target_array), 1)))
    return source, ids_array, target, target_ids, rotation


def estimate_features(
    cloud: o3d.geometry.PointCloud, view_direction: np.ndarray
) -> np.ndarray:
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=NORMAL_RADIUS, max_nn=MAX_NORMAL_NEIGHBORS
        )
    )
    cloud.orient_normals_to_align_with_direction(view_direction)
    feature = o3d.pipelines.registration.compute_fpfh_feature(
        cloud,
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=FEATURE_RADIUS, max_nn=MAX_FEATURE_NEIGHBORS
        ),
    )
    return np.asarray(feature.data.T, dtype=np.float64)


def nearest_two(query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Busca dos vecinos de descriptor por distancia euclídea, con desempate estable."""
    indices = np.empty((len(query), 2), dtype=np.int32)
    distances = np.empty((len(query), 2), dtype=np.float64)
    for index, vector in enumerate(query):
        squared = np.sum((reference - vector) ** 2, axis=1)
        order = np.argsort(squared, kind="stable")[:2]
        indices[index] = order
        distances[index] = np.sqrt(squared[order])
    return indices[:, 0], distances[:, 0], distances[:, 1]


def analyze_matches(
    source_features: np.ndarray,
    target_features: np.ndarray,
    source_ids: np.ndarray,
    target_ids: np.ndarray,
) -> tuple[list[dict[str, float | int | bool]], dict[str, float | int]]:
    nearest, first_distance, second_distance = nearest_two(source_features, target_features)
    target_to_source, _, _ = nearest_two(target_features, source_features)
    mutual = target_to_source[nearest] == np.arange(len(nearest))
    ratio = first_distance / np.maximum(second_distance, 1e-12)
    keep = mutual & (ratio < RATIO_LIMIT)
    correct = target_ids[nearest] == source_ids
    shared_source_count = int(np.count_nonzero(np.isin(source_ids, target_ids[target_ids >= 0])))

    rows: list[dict[str, float | int | bool]] = []
    for source_index in range(len(nearest)):
        target_index = int(nearest[source_index])
        rows.append(
            {
                "source_index": source_index,
                "target_index": target_index,
                "descriptor_distancia_1": float(first_distance[source_index]),
                "descriptor_distancia_2": float(second_distance[source_index]),
                "razon": float(ratio[source_index]),
                "mutua": bool(mutual[source_index]),
                "retenida": bool(keep[source_index]),
                "verdadera": bool(correct[source_index]),
            }
        )

    def summary(mask: np.ndarray) -> dict[str, float | int]:
        count = int(np.count_nonzero(mask))
        true_count = int(np.count_nonzero(mask & correct))
        return {
            "candidatas": count,
            "correctas": true_count,
            "precision": true_count / count if count else 0.0,
            "recall": true_count / shared_source_count if shared_source_count else 0.0,
        }

    metrics: dict[str, float | int] = {
        "puntos_origen": len(source_ids),
        "puntos_destino": len(target_ids),
        "puntos_compartidos": shared_source_count,
        "descriptores_origen": len(source_features),
        "descriptores_destino": len(target_features),
        "dimension_fpfh": int(source_features.shape[1]),
        "radio_normales_m": NORMAL_RADIUS,
        "radio_fpfh_m": FEATURE_RADIUS,
        "limite_razon": RATIO_LIMIT,
        **{f"sin_filtro_{key}": value for key, value in summary(np.ones(len(keep), dtype=bool)).items()},
        **{f"mutuas_y_razon_{key}": value for key, value in summary(keep).items()},
    }
    return rows, metrics


def write_outputs(
    output_dir: Path,
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    rows: list[dict[str, float | int | bool]],
    metrics: dict[str, float | int],
) -> None:
    import csv

    output_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_dir / "1_nube_origen.ply"), source, write_ascii=True)
    o3d.io.write_point_cloud(str(output_dir / "1_nube_destino.ply"), target, write_ascii=True)
    decisions = copy.deepcopy(source)
    decision_colors = np.tile(REJECTED_COLOR, (len(rows), 1))
    for row in rows:
        if row["retenida"]:
            decision_colors[int(row["source_index"])] = (
                TRUE_COLOR if row["verdadera"] else FALSE_COLOR
            )
    decisions.colors = o3d.utility.Vector3dVector(decision_colors)
    o3d.io.write_point_cloud(
        str(output_dir / "1_nube_origen_decisiones.ply"), decisions, write_ascii=True
    )
    with (output_dir / "1_correspondencias.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: str(value).lower()
                    if isinstance(value, bool)
                    else f"{value:.6f}"
                    if isinstance(value, float)
                    else value
                    for key, value in row.items()
                }
            )
    with (output_dir / "1_metricas_correspondencias.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("metrica", "valor"))
        for key, value in metrics.items():
            writer.writerow((key, f"{value:.6f}" if isinstance(value, float) else value))


def render_comparison(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    rows: list[dict[str, float | int | bool]],
    output_path: Path,
) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from open3d.visualization import rendering

    def render_panel(filtered: bool) -> Image.Image:
        candidates = [row for row in rows if (not filtered or row["retenida"])]
        selected_positions = np.linspace(0, len(candidates) - 1, min(70, len(candidates)), dtype=int)
        selected = [candidates[position] for position in selected_positions]
        source_points = np.asarray(source.points)
        target_points = np.asarray(target.points)
        displayed_target = target_points + DISPLAY_OFFSET
        line_points: list[np.ndarray] = []
        line_pairs: list[list[int]] = []
        line_colors: list[np.ndarray] = []
        for row in selected:
            source_index = int(row["source_index"])
            target_index = int(row["target_index"])
            first = len(line_points)
            line_points.extend((source_points[source_index], displayed_target[target_index]))
            line_pairs.append([first, first + 1])
            line_colors.append(TRUE_COLOR if row["verdadera"] else FALSE_COLOR)

        source_display = o3d.geometry.PointCloud(source)
        target_display = o3d.geometry.PointCloud(target)
        target_display.translate(DISPLAY_OFFSET)
        lines = o3d.geometry.LineSet()
        lines.points = o3d.utility.Vector3dVector(np.asarray(line_points))
        lines.lines = o3d.utility.Vector2iVector(np.asarray(line_pairs, dtype=np.int32))
        lines.colors = o3d.utility.Vector3dVector(np.asarray(line_colors))

        renderer = rendering.OffscreenRenderer(500, 330)
        cloud_material = rendering.MaterialRecord()
        cloud_material.shader = "defaultUnlit"
        cloud_material.point_size = 4.0
        line_material = rendering.MaterialRecord()
        line_material.shader = "unlitLine"
        line_material.line_width = 2.0
        renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])
        renderer.scene.add_geometry("source", source_display, cloud_material)
        renderer.scene.add_geometry("target", target_display, cloud_material)
        renderer.scene.add_geometry("matches", lines, line_material)
        points = np.vstack((source_points, displayed_target))
        center = points.mean(axis=0)
        extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
        direction = np.array([0.0, -0.2, 1.0])
        direction /= np.linalg.norm(direction)
        eye = center + direction * extent * 1.8
        renderer.setup_camera(48.0, center, eye, [0.0, 1.0, 0.0])
        image = Image.fromarray(np.asarray(renderer.render_to_image())).convert("RGB")
        del renderer
        return image

    panels = [render_panel(False), render_panel(True)]
    margin, gap, header, title_height, footer = 30, 22, 90, 34, 48
    panel_width, panel_height = 500, 330
    canvas = Image.new(
        "RGB", (margin * 2 + panel_width * 2 + gap, header + title_height + panel_height + footer), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )

    def font(size: int):
        for candidate in font_candidates:
            if Path(candidate).exists():
                return ImageFont.truetype(candidate, size=size)
        return ImageFont.load_default()

    draw.text((margin, 16), "Un descriptor propone; el filtro selecciona candidatos", fill="#101828", font=font(25))
    draw.text((margin, 54), "Verde = correspondencia conocida · rojo = falsa · cada panel enseña 70 pares", fill="#475467", font=font(15))
    totals = [len(rows), sum(bool(row["retenida"]) for row in rows)]
    correct = [sum(bool(row["verdadera"]) for row in rows), sum(bool(row["retenida"]) and bool(row["verdadera"]) for row in rows)]
    labels = [
        f"Vecino más cercano: {totals[0]} candidatos · {correct[0]} correctos",
        f"Mutuos + razón < {RATIO_LIMIT:.1f}: {totals[1]} · {correct[1]} correctos",
    ]
    for index, (panel, label) in enumerate(zip(panels, labels)):
        x = margin + index * (panel_width + gap)
        y = header
        draw.rounded_rectangle((x, y, x + panel_width, y + title_height + panel_height), radius=12, fill="#f8fafc", outline="#d0d5dd", width=2)
        draw.text((x + 12, y + 7), label, fill="#101828", font=font(15))
        canvas.paste(panel, (x, y + title_height))
    draw.text((margin, canvas.height - 32), "Las nubes se separan solo para dibujar los pares; el programa no estima ni aplica una pose.", fill="#475467", font=font(14))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    print(f"Figura: {output_path.resolve()} ({canvas.width} × {canvas.height})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("salidas-fpfh"))
    parser.add_argument("--figura", type=Path, help="genera una comparativa con OffscreenRenderer")
    args = parser.parse_args()

    source, source_ids, target, target_ids, rotation = create_scene()
    source_features = estimate_features(source, np.array([0.0, 0.0, 1.0]))
    target_direction = rotation @ np.array([0.0, 0.0, 1.0])
    target_features = estimate_features(target, target_direction)
    rows, metrics = analyze_matches(source_features, target_features, source_ids, target_ids)
    write_outputs(args.salida, source, target, rows, metrics)
    for name in ("sin_filtro", "mutuas_y_razon"):
        print(
            f"{name}: {metrics[name + '_candidatas']} candidatas, "
            f"precisión={metrics[name + '_precision']:.3f}, "
            f"recall={metrics[name + '_recall']:.3f}"
        )
    print(
        f"Puntos: origen={len(source.points)}, destino={len(target.points)}; "
        f"FPFH: {source_features.shape[1]} dimensiones"
    )
    if args.figura:
        render_comparison(source, target, rows, args.figura)


if __name__ == "__main__":
    main()
