#!/usr/bin/env python3
"""Reduce una escena sintética con varios tamaños de voxel."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# El modo opcional de figura usa EGL sin pantalla; debe fijarse antes de Open3D.
os.environ["EGL_PLATFORM"] = "surfaceless"

import numpy as np
import open3d as o3d


VOXEL_SIZES = (0.02, 0.05, 0.10)
GROUND_COLOR = np.array([0.60, 0.67, 0.72], dtype=np.float64)
FEATURES = (
    (-30, 2, np.array([0.90, 0.22, 0.20])),
    (0, 6, np.array([0.98, 0.62, 0.12])),
    (30, 12, np.array([0.20, 0.48, 0.88])),
)


def create_sample_cloud() -> o3d.geometry.PointCloud:
    """Construye un suelo muestreado y tres resaltes de anchura distinta.

    Las coordenadas internas se generan en centímetros enteros para que las
    dos implementaciones produzcan la misma geometría sintética.
    """
    colors_by_point: dict[tuple[int, int, int], np.ndarray] = {}
    for x_cm in range(-50, 51, 2):
        for y_cm in range(-30, 31, 2):
            colors_by_point[(x_cm, y_cm, 0)] = GROUND_COLOR

    depth_cm = 8
    height_cm = 16
    for center_x_cm, width_cm, color in FEATURES:
        x_min = center_x_cm - width_cm // 2
        x_max = center_x_cm + width_cm // 2
        y_min, y_max = -depth_cm // 2, depth_cm // 2

        # Cara superior.
        for x_cm in range(x_min, x_max + 1):
            for y_cm in range(y_min, y_max + 1):
                colors_by_point[(x_cm, y_cm, height_cm)] = color

        # Cuatro caras laterales, desde 1 cm sobre el suelo.
        for z_cm in range(1, height_cm + 1):
            for y_cm in range(y_min, y_max + 1):
                colors_by_point[(x_min, y_cm, z_cm)] = color
                colors_by_point[(x_max, y_cm, z_cm)] = color
            for x_cm in range(x_min, x_max + 1):
                colors_by_point[(x_cm, y_min, z_cm)] = color
                colors_by_point[(x_cm, y_max, z_cm)] = color

    keys = sorted(colors_by_point)
    points = np.asarray(keys, dtype=np.float64) / 100.0
    colors = np.asarray([colors_by_point[key] for key in keys], dtype=np.float64)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def save_downsampled_clouds(
    cloud: o3d.geometry.PointCloud, output_dir: Path
) -> list[tuple[float, o3d.geometry.PointCloud]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    original_path = output_dir / "1_nube_original.ply"
    if not o3d.io.write_point_cloud(str(original_path), cloud, write_ascii=True):
        raise RuntimeError(f"No se pudo escribir {original_path}")

    results = []
    metrics_path = output_dir / "1_metricas_voxel.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as metrics_file:
        metrics_file.write("voxel_size_m,puntos,retencion_pct,reduccion_pct\n")
        original_count = len(cloud.points)
        for voxel_size in VOXEL_SIZES:
            reduced = cloud.voxel_down_sample(voxel_size)
            output_path = output_dir / f"1_nube_voxel_s{voxel_size:.2f}m.ply"
            if not o3d.io.write_point_cloud(
                str(output_path), reduced, write_ascii=True
            ):
                raise RuntimeError(f"No se pudo escribir {output_path}")
            count = len(reduced.points)
            retention = 100.0 * count / original_count
            reduction = 100.0 - retention
            metrics_file.write(
                f"{voxel_size:.2f},{count},{retention:.4f},{reduction:.4f}\n"
            )
            results.append((voxel_size, reduced))
            print(
                f"voxel={voxel_size:.2f} m: {count} puntos; "
                f"retención={retention:.2f} %; reducción={reduction:.2f} %"
            )
    print(f"Original: {original_count} puntos")
    print(f"Métricas: {metrics_path.resolve()}")
    return results


def load_font(size: int):
    from PIL import ImageFont

    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def render_comparison(
    original: o3d.geometry.PointCloud,
    results: list[tuple[float, o3d.geometry.PointCloud]],
    output_path: Path,
) -> None:
    from PIL import Image, ImageDraw
    from open3d.visualization import rendering

    panel_width, panel_height = 440, 300
    renderer = rendering.OffscreenRenderer(panel_width, panel_height)
    renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])
    point_material = rendering.MaterialRecord()
    point_material.shader = "defaultUnlit"
    point_material.point_size = 6.0
    center = original.get_center()
    bounds = original.get_axis_aligned_bounding_box()
    extent = float(np.max(bounds.get_extent()))
    direction = np.array([2.4, -3.2, 2.3], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eye = center + direction * extent * 1.9

    scenes = [(None, original), *results]
    panels = []
    for index, (voxel_size, cloud) in enumerate(scenes):
        renderer.scene.clear_geometry()
        renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])
        renderer.scene.add_geometry(f"cloud_{index}", cloud, point_material)
        renderer.setup_camera(42.0, center, eye, [0.0, 0.0, 1.0])
        pixels = np.asarray(renderer.render_to_image())
        panels.append(Image.fromarray(pixels).convert("RGB"))
    del renderer

    margin, gap = 34, 20
    header_height, footer_height = 110, 64
    panel_top = header_height
    panel_bottom = panel_top + panel_height
    canvas_width = margin * 2 + panel_width * len(panels) + gap * (len(panels) - 1)
    canvas_height = panel_bottom + footer_height
    canvas = Image.new("RGB", (canvas_width, canvas_height), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    title_font, panel_font, note_font = (
        load_font(27),
        load_font(19),
        load_font(15),
    )
    draw.text(
        (margin, 22),
        "Reducir puntos con una cuadrícula voxel",
        fill="#101828",
        font=title_font,
    )
    draw.text(
        (margin, 62),
        "Un representante promedio por celda ocupada · unidades en metros",
        fill="#475467",
        font=note_font,
    )

    labels = [f"Original · {len(original.points)} puntos"] + [
        f"s = {size:.2f} m · {len(cloud.points)} puntos"
        for size, cloud in results
    ]
    for index, (panel, label) in enumerate(zip(panels, labels)):
        x = margin + index * (panel_width + gap)
        draw.rounded_rectangle(
            (x, panel_top - 5, x + panel_width, panel_bottom + 5),
            radius=12,
            fill="#f8fafc",
            outline="#d0d5dd",
            width=2,
        )
        draw.text((x + 12, panel_top + 5), label, fill="#101828", font=panel_font)
        canvas.paste(panel, (x, panel_top + 40))
    draw.text(
        (margin, canvas_height - 34),
        "Al aumentar s se reduce el coste y pueden desaparecer detalles estrechos.",
        fill="#475467",
        font=note_font,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    print(f"Comparativa: {output_path.resolve()} ({canvas.width} × {canvas.height})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("salidas"),
        help="carpeta para PLY y CSV",
    )
    parser.add_argument(
        "--figura",
        type=Path,
        help="si se indica, renderiza la comparativa en esta ruta PNG",
    )
    args = parser.parse_args()

    cloud = create_sample_cloud()
    results = save_downsampled_clouds(cloud, args.salida)
    if args.figura:
        render_comparison(cloud, results, args.figura)


if __name__ == "__main__":
    main()
