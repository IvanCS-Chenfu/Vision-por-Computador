#!/usr/bin/env python3
"""Compara la estimación de normales al cambiar el radio del vecindario."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ["EGL_PLATFORM"] = "surfaceless"

import numpy as np
import open3d as o3d


RADII = (0.05, 0.10, 0.20)
MAX_NEIGHBORS = 60
CAMERA = np.array([1.0, -1.0, 1.0], dtype=np.float64)
REGION_NAMES = ("suelo_denso", "suelo_disperse", "pared", "banda_arista", "total")


def create_corner_cloud() -> tuple[o3d.geometry.PointCloud, np.ndarray, np.ndarray]:
    """Genera dos planos perpendiculares, una zona menos densa y ruido leve."""
    points: list[tuple[float, float, float]] = []
    truth_normals: list[tuple[float, float, float]] = []
    regions: list[int] = []

    # Suelo de muestreo denso, paso 2 cm.
    for x_cm in range(-40, -1, 2):
        ix = (x_cm + 40) // 2
        for y_cm in range(-50, 1, 2):
            iy = (y_cm + 50) // 2
            z = 0.0015 * np.sin(ix * 1.7 + iy * 0.9)
            points.append((x_cm / 100.0, y_cm / 100.0, z))
            truth_normals.append((0.0, 0.0, 1.0))
            regions.append(0)

    # Continuación del suelo, paso 4 cm para representar menor densidad.
    for x_cm in range(-40, -3, 4):
        ix = (x_cm + 40) // 4
        for y_cm in range(4, 51, 4):
            iy = (y_cm - 4) // 4
            z = 0.0015 * np.sin(ix * 1.7 + iy * 0.9 + 0.4)
            points.append((x_cm / 100.0, y_cm / 100.0, z))
            truth_normals.append((0.0, 0.0, 1.0))
            regions.append(1)

    # Pared vertical, paso 2 cm; su normal verdadera apunta hacia +X.
    for y_cm in range(-50, 51, 2):
        iy = (y_cm + 50) // 2
        for z_cm in range(2, 51, 2):
            iz = (z_cm - 2) // 2
            x = 0.0015 * np.sin(iy * 0.7 + iz * 0.4)
            points.append((x, y_cm / 100.0, z_cm / 100.0))
            truth_normals.append((1.0, 0.0, 0.0))
            regions.append(2)

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    return (
        cloud,
        np.asarray(truth_normals, dtype=np.float64),
        np.asarray(regions, dtype=np.int32),
    )


def color_by_normal(cloud: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    result = o3d.geometry.PointCloud(cloud)
    normals = np.asarray(result.normals)
    colors = np.abs(normals)
    lengths = np.linalg.norm(colors, axis=1)
    colors[lengths < 1e-8] = (0.45, 0.45, 0.45)
    result.colors = o3d.utility.Vector3dVector(colors)
    return result


def valid_normal_mask(normals: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(normals, axis=1)
    return np.all(np.isfinite(normals), axis=1) & (lengths > 1e-8)


def metric_rows(
    radius: float,
    points: np.ndarray,
    normals: np.ndarray,
    truth_normals: np.ndarray,
    regions: np.ndarray,
) -> list[tuple[float, int, str, int, int, float, float, float]]:
    valid = valid_normal_mask(normals)
    dots = np.einsum("ij,ij->i", normals, truth_normals)
    angles = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    edge_band = np.sqrt(points[:, 0] ** 2 + points[:, 2] ** 2) <= 0.08
    selections = (
        regions == 0,
        regions == 1,
        regions == 2,
        edge_band,
        np.ones(len(points), dtype=bool),
    )
    rows = []
    for name, selection in zip(REGION_NAMES, selections):
        selected_valid = selection & valid
        errors = angles[selected_valid]
        rows.append(
            (
                radius,
                MAX_NEIGHBORS,
                name,
                int(np.count_nonzero(selection)),
                int(len(errors)),
                float(np.mean(errors)) if len(errors) else float("nan"),
                float(np.median(errors)) if len(errors) else float("nan"),
                float(np.percentile(errors, 90)) if len(errors) else float("nan"),
            )
        )
    return rows


def save_comparison_figure(
    clouds: list[tuple[float, o3d.geometry.PointCloud]], output_path: Path
) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from open3d.visualization import rendering

    panel_width, render_height = 450, 296
    title_height = 34
    panel_height = render_height + title_height
    renderer = rendering.OffscreenRenderer(panel_width, render_height)
    point_material = rendering.MaterialRecord()
    point_material.shader = "defaultUnlit"
    point_material.point_size = 5.0
    line_material = rendering.MaterialRecord()
    line_material.shader = "unlitLine"
    line_material.line_width = 2.0

    all_points = np.asarray(clouds[0][1].points)
    center = all_points.mean(axis=0)
    extent = float(np.max(all_points.max(axis=0) - all_points.min(axis=0)))
    view = np.array([1.8, -2.4, 1.7], dtype=np.float64)
    view /= np.linalg.norm(view)
    eye = center + view * extent * 2.0
    panels = []

    for index, (radius, cloud) in enumerate(clouds):
        renderer.scene.clear_geometry()
        renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])
        renderer.scene.add_geometry(f"cloud_{index}", cloud, point_material)

        points = np.asarray(cloud.points)
        normals = np.asarray(cloud.normals)
        stride = 18
        sample_indices = np.arange(0, len(points), stride, dtype=np.int32)
        line_points = np.vstack(
            (points[sample_indices], points[sample_indices] + normals[sample_indices] * 0.045)
        )
        count = len(sample_indices)
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(line_points),
            lines=o3d.utility.Vector2iVector(
                np.column_stack((np.arange(count), np.arange(count) + count))
            ),
        )
        line_colors = np.tile((0.08, 0.08, 0.08), (count, 1))
        line_set.colors = o3d.utility.Vector3dVector(line_colors)
        renderer.scene.add_geometry(f"normals_{index}", line_set, line_material)
        renderer.setup_camera(43.0, center, eye, [0.0, 0.0, 1.0])
        panels.append(Image.fromarray(np.asarray(renderer.render_to_image())).convert("RGB"))
    del renderer

    margin, gap = 30, 18
    header_height, footer_height = 100, 54
    width = margin * 2 + panel_width * len(panels) + gap * (len(panels) - 1)
    height = header_height + panel_height + footer_height
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font_paths = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )

    def font(size: int):
        for path in font_paths:
            if Path(path).exists():
                return ImageFont.truetype(path, size=size)
        return ImageFont.load_default()

    draw.text((margin, 20), "La escala del vecindario cambia la normal", fill="#101828", font=font(27))
    draw.text((margin, 62), "Misma esquina; colores y trazos representan la orientación estimada", fill="#475467", font=font(16))
    labels = [f"radio = {radius:.2f} m · max_nn = {MAX_NEIGHBORS}" for radius, _ in clouds]
    for index, (panel, label) in enumerate(zip(panels, labels)):
        x = margin + index * (panel_width + gap)
        draw.rounded_rectangle((x, header_height - 5, x + panel_width, header_height + panel_height + 5), radius=12, fill="#f8fafc", outline="#d0d5dd", width=2)
        draw.text((x + 12, header_height + 5), label, fill="#101828", font=font(18))
        canvas.paste(panel, (x, header_height + title_height))
    draw.text((margin, height - 33), "Radios grandes promedian más puntos, pero pueden abarcar ambas caras de la arista.", fill="#475467", font=font(15))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    print(f"Comparativa: {output_path.resolve()} ({width} × {height})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("salidas"))
    parser.add_argument("--figura", type=Path, help="genera una comparativa PNG con OffscreenRenderer")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    cloud, truth_normals, regions = create_corner_cloud()
    points = np.asarray(cloud.points)
    input_path = args.salida / "1_esquina_original.ply"
    if not o3d.io.write_point_cloud(str(input_path), cloud, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {input_path}")

    all_rows = []
    rendered_clouds = []
    for radius in RADII:
        estimated = o3d.geometry.PointCloud(cloud)
        estimated.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius, max_nn=MAX_NEIGHBORS
            )
        )
        estimated.orient_normals_towards_camera_location(CAMERA)
        output_cloud = color_by_normal(estimated)
        output_path = args.salida / f"1_normales_radio_{int(radius * 100):02d}cm.ply"
        if not o3d.io.write_point_cloud(str(output_path), output_cloud, write_ascii=True):
            raise RuntimeError(f"No se pudo escribir {output_path}")
        normals = np.asarray(estimated.normals)
        rows = metric_rows(radius, points, normals, truth_normals, regions)
        all_rows.extend(rows)
        total = rows[-1]
        edge = rows[-2]
        print(
            f"radio={radius:.2f} m: mediana={total[6]:.3f}°, "
            f"p90={total[7]:.3f}°; banda de arista p90={edge[7]:.3f}°"
        )
        rendered_clouds.append((radius, output_cloud))

    csv_path = args.salida / "1_metricas_normales.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        csv_file.write(
            "radio_m,max_nn,region,puntos,validos,error_medio_deg,"
            "error_mediano_deg,error_p90_deg\n"
        )
        for row in all_rows:
            radius, max_nn, region, count, valid, mean, median, p90 = row
            csv_file.write(
                f"{radius:.2f},{max_nn},{region},{count},{valid},"
                f"{mean:.4f},{median:.4f},{p90:.4f}\n"
            )
    print(f"Entrada: {len(points)} puntos ({input_path.resolve()})")
    print(f"Métricas: {csv_path.resolve()}")
    if args.figura:
        save_comparison_figure(rendered_clouds, args.figura)


if __name__ == "__main__":
    main()
