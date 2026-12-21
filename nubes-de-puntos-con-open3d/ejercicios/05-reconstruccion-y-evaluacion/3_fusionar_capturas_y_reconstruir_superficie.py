#!/usr/bin/env python3
"""Fusiona dos capturas registradas y reconstruye una malla local con BPA."""

from __future__ import annotations

import argparse
import copy
import csv
import os
from pathlib import Path

os.environ["EGL_PLATFORM"] = "surfaceless"

import numpy as np
import open3d as o3d


ROWS = 34
COLUMNS = 26
VOXEL_SIZE = 0.035
NORMAL_RADIUS = 0.085
BALL_RADII = (0.045, 0.065, 0.09)
SOURCE_COLOR = np.array([0.10, 0.48, 0.88])
TARGET_COLOR = np.array([0.96, 0.56, 0.14])


def rotation_matrix() -> np.ndarray:
    ax, ay, az = np.deg2rad([-13.0, 18.0, 22.0])
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def create_captures() -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, np.ndarray]:
    """Genera dos parches parciales conocidos; la segunda captura está en otro marco."""
    surface = []
    shared = []
    ids = []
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
            surface.append((x, y, z))
            if x > -0.38 and y < 0.29:
                shared.append((x, y, z))
                ids.append(row * COLUMNS + column)

    rotation = rotation_matrix()
    translation = np.array([0.32, -0.17, 0.23])
    shared_array = np.asarray(shared)
    ids_array = np.asarray(ids, dtype=np.float64)
    noise = np.column_stack((
        0.00025 * np.sin(ids_array * 0.71),
        0.00025 * np.cos(ids_array * 1.13),
        0.00025 * np.sin(ids_array * 0.37 + 0.9),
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

    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(surface)))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_points))
    source.paint_uniform_color(SOURCE_COLOR)
    target.paint_uniform_color(TARGET_COLOR)
    target_to_source = np.eye(4)
    target_to_source[:3, :3] = rotation.T
    target_to_source[:3, 3] = -rotation.T @ translation
    return source, target, target_to_source


def make_surface(cloud: o3d.geometry.PointCloud) -> o3d.geometry.TriangleMesh:
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(NORMAL_RADIUS, 40))
    cloud.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0]))
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        cloud, o3d.utility.DoubleVector(BALL_RADII)
    )
    mesh.compute_vertex_normals()
    return mesh


def write_csv(path: Path, source: o3d.geometry.PointCloud,
              target: o3d.geometry.PointCloud, fused: o3d.geometry.PointCloud,
              reduced: o3d.geometry.PointCloud, mesh: o3d.geometry.TriangleMesh) -> None:
    rows = [
        ("captura_a", len(source.points)),
        ("captura_b_registrada", len(target.points)),
        ("fusion_por_acumulacion", len(fused.points)),
        ("fusion_voxel_035_m", len(reduced.points)),
        ("vertices_malla_bpa", len(mesh.vertices)),
        ("triangulos_malla_bpa", len(mesh.triangles)),
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("elemento", "cantidad"))
        writer.writerows(rows)


def render_figure(source: o3d.geometry.PointCloud, target_raw: o3d.geometry.PointCloud,
                  target_registered: o3d.geometry.PointCloud,
                  fused: o3d.geometry.PointCloud, mesh: o3d.geometry.TriangleMesh,
                  output: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from open3d.visualization import rendering

    overlays = [
        ("Capturas en marcos distintos", [source, target_raw]),
        ("Capturas en marco común", [source, target_registered]),
        ("Acumulación de puntos", [fused]),
        ("Malla BPA y puntos de soporte", [mesh, fused]),
    ]
    all_points = np.vstack((np.asarray(source.points), np.asarray(target_raw.points),
                            np.asarray(target_registered.points)))
    center = all_points.mean(axis=0)
    extent = float(np.max(all_points.max(axis=0) - all_points.min(axis=0)))
    direction = np.array([1.5, -3.2, 2.2], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eye = center + direction * extent * 1.9
    panels = []
    for _, geometries in overlays:
        renderer = rendering.OffscreenRenderer(440, 300)
        renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])
        for index, geometry in enumerate(geometries):
            material = rendering.MaterialRecord()
            if isinstance(geometry, o3d.geometry.PointCloud):
                material.shader = "defaultUnlit"
                material.point_size = 5.0
            else:
                material.shader = "defaultLit"
                material.base_color = [0.12, 0.78, 0.30, 0.86]
            renderer.scene.add_geometry(f"geometry_{index}", geometry, material)
        renderer.setup_camera(45.0, center, eye, [0.0, 0.0, 1.0])
        panels.append(Image.fromarray(np.asarray(renderer.render_to_image())).convert("RGB"))
        del renderer

    margin, gap, title_height, footer = 24, 16, 44, 44
    panel_w, panel_h = 440, 300
    canvas = Image.new("RGB", (margin * 2 + panel_w * 2 + gap,
                               margin * 2 + (panel_h + title_height) * 2 + gap + footer), "white")
    draw = ImageDraw.Draw(canvas)
    font_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )
    font_path = next((candidate for candidate in font_candidates if Path(candidate).exists()), None)
    font = ImageFont.truetype(font_path, 18) if font_path else ImageFont.load_default()
    small = ImageFont.truetype(font_path, 14) if font_path else ImageFont.load_default()
    for index, ((title, _), panel) in enumerate(zip(overlays, panels)):
        row, column = divmod(index, 2)
        x = margin + column * (panel_w + gap)
        y = margin + row * (panel_h + title_height + gap)
        draw.text((x, y), title, fill="#172033", font=font)
        canvas.paste(panel, (x, y + title_height))
    draw.text((margin, canvas.height - footer + 4),
              "Azul: captura A · naranja: captura B · verde: triángulos estimados por BPA",
              fill="#344054", font=small)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=Path("salidas-fusion"))
    parser.add_argument("--figura", type=Path, default=None)
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    source, target_raw, target_to_source = create_captures()
    target = copy.deepcopy(target_raw)
    target.transform(target_to_source)
    fused = source + target
    reduced = fused.voxel_down_sample(VOXEL_SIZE)
    mesh_input = copy.deepcopy(reduced)
    mesh = make_surface(mesh_input)

    outputs = {
        "3_captura_a.ply": source,
        "3_captura_b_registrada.ply": target,
        "3_nube_fusionada.ply": fused,
        "3_nube_fusionada_voxel.ply": reduced,
    }
    for filename, cloud in outputs.items():
        o3d.io.write_point_cloud(str(args.salida / filename), cloud, write_ascii=True)
    o3d.io.write_triangle_mesh(str(args.salida / "3_malla_ball_pivoting.ply"), mesh, write_ascii=True)
    write_csv(args.salida / "3_metricas_fusion.csv", source, target, fused, reduced, mesh)
    if args.figura:
        render_figure(source, target_raw, target, fused, mesh, args.figura)
    print(f"Captura A: {len(source.points)} puntos")
    print(f"Captura B registrada: {len(target.points)} puntos")
    print(f"Acumulación: {len(fused.points)} puntos; voxelización: {len(reduced.points)}")
    print(f"Malla BPA: {len(mesh.vertices)} vértices, {len(mesh.triangles)} triángulos")
    print(f"Salidas: {args.salida}")


if __name__ == "__main__":
    main()
