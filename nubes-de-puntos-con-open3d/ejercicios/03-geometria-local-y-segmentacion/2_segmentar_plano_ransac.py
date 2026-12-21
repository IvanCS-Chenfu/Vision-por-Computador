#!/usr/bin/env python3
"""Compara segmentación de plano con RANSAC y etiquetas sintéticas conocidas."""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import dataclass
from pathlib import Path

os.environ["EGL_PLATFORM"] = "surfaceless"

import numpy as np
import open3d as o3d


RANDOM_SEED = 0
PROBABILITY = 1.0
CLASS_NAMES = ("plano_objetivo", "escalon_cercano", "pared_secundaria", "fondo_alejado")
INLIER_COLOR = np.array([0.10, 0.62, 0.43])
OUTLIER_COLOR = np.array([0.90, 0.24, 0.20])


@dataclass(frozen=True)
class Configuration:
    name: str
    threshold: float
    sample_size: int
    iterations: int


CONFIGURATIONS = (
    Configuration("umbral_003", 0.003, 3, 500),
    Configuration("umbral_015", 0.015, 3, 500),
    Configuration("umbral_040", 0.040, 3, 500),
    Configuration("muestra_4", 0.015, 4, 500),
    Configuration("iteraciones_001", 0.015, 3, 1),
    Configuration("iteraciones_005", 0.015, 3, 5),
)


def create_scene() -> tuple[o3d.geometry.PointCloud, np.ndarray]:
    """Construye un plano dominante, un escalón, una pared y fondo disperso."""
    points: list[tuple[float, float, float]] = []
    labels: list[int] = []

    # Plano dominante: 800 puntos con perturbación vertical determinista.
    for ix in range(40):
        x = -0.50 + ix * 0.025
        for iy in range(20):
            y = -0.25 + iy * 0.025
            z = 0.0025 * np.sin(ix * 0.77 + iy * 1.13) + 0.001 * np.cos(
                ix * 0.30 - iy * 0.91
            )
            points.append((x, y, z))
            labels.append(0)

    # Escalón bajo: geometría real cercana al plano, sensible al umbral.
    for ix in range(10):
        x = 0.05 + ix * 0.02
        for iy in range(10):
            y = -0.10 + iy * 0.02
            z = 0.027 + 0.001 * np.sin(ix * 0.8 + iy * 0.6)
            points.append((x, y, z))
            labels.append(1)

    # Pared secundaria, perpendicular al plano de mayor soporte.
    for iy in range(20):
        y = -0.25 + iy * 0.025
        for iz in range(11):
            z = 0.05 + iz * 0.025
            x = 0.55 + 0.001 * np.sin(iy * 0.7 + iz * 0.4)
            points.append((x, y, z))
            labels.append(2)

    # Fondo disperso determinista, alejado de los planos de la escena.
    for index in range(700):
        x = ((index * 37) % 997) / 997.0 * 1.6 - 0.8
        y = ((index * 101 + 17) % 991) / 991.0 * 1.2 - 0.6
        z = 0.10 + ((index * 211 + 43) % 983) / 983.0 * 0.8
        points.append((x, y, z))
        labels.append(3)

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    return cloud, np.asarray(labels, dtype=np.int32)


def normalized_plane(model: np.ndarray) -> np.ndarray:
    model = np.asarray(model, dtype=np.float64).copy()
    length = float(np.linalg.norm(model[:3]))
    if length <= 1e-12:
        raise RuntimeError("RANSAC devolvió un plano degenerado")
    model /= length
    if model[2] < 0:
        model *= -1.0
    return model


def make_decision_cloud(
    cloud: o3d.geometry.PointCloud, inlier_indices: list[int]
) -> o3d.geometry.PointCloud:
    accepted = np.zeros(len(cloud.points), dtype=bool)
    accepted[np.asarray(inlier_indices, dtype=np.int64)] = True
    colors = np.tile(OUTLIER_COLOR, (len(accepted), 1))
    colors[accepted] = INLIER_COLOR
    result = copy.deepcopy(cloud)
    result.colors = o3d.utility.Vector3dVector(colors)
    return result


def calculate_rows(
    config: Configuration, labels: np.ndarray, inlier_indices: list[int], model: np.ndarray
) -> list[tuple[str, float, int, int, str, int, int, int, float, float, float, float, float]]:
    accepted = np.zeros(len(labels), dtype=bool)
    accepted[np.asarray(inlier_indices, dtype=np.int64)] = True
    target_total = int(np.count_nonzero(labels == 0))
    true_positive = int(np.count_nonzero((labels == 0) & accepted))
    precision = true_positive / len(inlier_indices) if inlier_indices else 0.0
    recall = true_positive / target_total if target_total else 0.0
    rows = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        selection = labels == class_id
        total = int(np.count_nonzero(selection))
        kept = int(np.count_nonzero(selection & accepted))
        rows.append(
            (
                config.name,
                config.threshold,
                config.sample_size,
                config.iterations,
                class_name,
                total,
                kept,
                total - kept,
                precision,
                recall,
                *map(float, model),
            )
        )
    rows.append(
        (
            config.name,
            config.threshold,
            config.sample_size,
            config.iterations,
            "total",
            len(labels),
            len(inlier_indices),
            len(labels) - len(inlier_indices),
            precision,
            recall,
            *map(float, model),
        )
    )
    return rows


def run_configuration(
    cloud: o3d.geometry.PointCloud,
    labels: np.ndarray,
    config: Configuration,
    output_dir: Path,
) -> tuple[Configuration, np.ndarray, list[int], o3d.geometry.PointCloud, list[tuple]]:
    o3d.utility.random.seed(RANDOM_SEED)
    model, inliers = cloud.segment_plane(
        distance_threshold=config.threshold,
        ransac_n=config.sample_size,
        num_iterations=config.iterations,
        probability=PROBABILITY,
    )
    model = normalized_plane(model)
    decision = make_decision_cloud(cloud, inliers)
    path = output_dir / f"2_{config.name}_decision.ply"
    if not o3d.io.write_point_cloud(str(path), decision, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {path}")
    rows = calculate_rows(config, labels, inliers, model)
    total = rows[-1]
    print(
        f"{config.name}: {total[6]}/{total[5]} inliers; "
        f"precisión={total[8]:.3f}; recall={total[9]:.3f}; "
        f"plano=({model[0]:.4f}, {model[1]:.4f}, {model[2]:.4f}, {model[3]:.4f})"
    )
    return config, model, inliers, decision, rows


def render_comparison(
    results: list[tuple[Configuration, np.ndarray, list[int], o3d.geometry.PointCloud, list[tuple]]],
    output_path: Path,
) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from open3d.visualization import rendering

    comparison = [results[0], results[2]]  # umbral estricto frente a amplio
    panel_width, image_height = 500, 330
    title_height = 58
    panel_height = image_height + title_height
    renderer = rendering.OffscreenRenderer(panel_width, image_height)
    material = rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.point_size = 5.0
    points = np.asarray(comparison[0][3].points)
    center = points.mean(axis=0)
    extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
    direction = np.array([2.0, -3.0, 2.1], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eye = center + direction * extent * 2.1
    panels = []
    for index, (_, _, _, decision, _) in enumerate(comparison):
        renderer.scene.clear_geometry()
        renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])
        renderer.scene.add_geometry(f"cloud_{index}", decision, material)
        renderer.setup_camera(43.0, center, eye, [0.0, 0.0, 1.0])
        panels.append(Image.fromarray(np.asarray(renderer.render_to_image())).convert("RGB"))
    del renderer

    margin, gap = 32, 24
    header_height, footer_height = 92, 54
    canvas_width = margin * 2 + panel_width * len(panels) + gap
    canvas_height = header_height + panel_height + footer_height
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )

    def font(size: int):
        for path in candidates:
            if Path(path).exists():
                return ImageFont.truetype(path, size=size)
        return ImageFont.load_default()

    draw.text((margin, 18), "El umbral define quién apoya el plano", fill="#101828", font=font(27))
    draw.text((margin, 57), "Misma nube y misma muestra: verde = inlier · rojo = outlier", fill="#475467", font=font(16))
    for index, (panel, result) in enumerate(zip(panels, comparison)):
        config, model, inliers, _, _ = result
        x = margin + index * (panel_width + gap)
        draw.rounded_rectangle((x, header_height - 5, x + panel_width, header_height + panel_height + 5), radius=12, fill="#f8fafc", outline="#d0d5dd", width=2)
        draw.text((x + 12, header_height + 6), f"umbral = {config.threshold:.3f} m · {len(inliers)} inliers", fill="#101828", font=font(18))
        draw.text((x + 12, header_height + 32), f"{model[0]:.3f}x + {model[1]:.3f}y + {model[2]:.3f}z + {model[3]:.3f} = 0", fill="#475467", font=font(13))
        canvas.paste(panel, (x, header_height + title_height))
    draw.text((margin, canvas_height - 34), "Un umbral amplio puede absorber geometría cercana; uno estricto puede perder puntos válidos.", fill="#475467", font=font(14))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    print(f"Comparativa: {output_path.resolve()} ({canvas.width} × {canvas.height})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("salidas"))
    parser.add_argument("--figura", type=Path, help="genera una comparativa PNG con OffscreenRenderer")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    cloud, labels = create_scene()
    input_path = args.salida / "2_nube_ransac_entrada.ply"
    if not o3d.io.write_point_cloud(str(input_path), cloud, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {input_path}")

    results = [run_configuration(cloud, labels, config, args.salida) for config in CONFIGURATIONS]
    rows = [row for result in results for row in result[4]]
    csv_path = args.salida / "2_metricas_ransac.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        csv_file.write(
            "configuracion,umbral_m,ransac_n,num_iterations,clase,puntos,"
            "inliers,outliers,precision_plano,recall_plano,a,b,c,d\n"
        )
        for row in rows:
            name, threshold, sample_size, iterations, class_name, total, kept, rejected, precision, recall, a, b, c, d = row
            csv_file.write(
                f"{name},{threshold:.3f},{sample_size},{iterations},{class_name},"
                f"{total},{kept},{rejected},{precision:.6f},{recall:.6f},"
                f"{a:.8f},{b:.8f},{c:.8f},{d:.8f}\n"
            )
    print(f"Entrada: {len(cloud.points)} puntos ({input_path.resolve()})")
    print(f"Métricas por clase: {csv_path.resolve()}")
    print("En cada *_decision.ply: verde = inlier; rojo = outlier.")
    if args.figura:
        render_comparison(results, args.figura)


if __name__ == "__main__":
    main()
