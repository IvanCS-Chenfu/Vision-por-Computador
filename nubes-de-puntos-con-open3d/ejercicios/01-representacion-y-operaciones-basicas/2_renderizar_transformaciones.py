#!/usr/bin/env python3
"""Genera una figura PNG de la nube en C, B y A con renderizado sin pantalla."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Filament usa EGL surfaceless para renderizar sin una sesión X11/Wayland.
os.environ["EGL_PLATFORM"] = "surfaceless"

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from open3d.visualization import rendering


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
    axis = axis / np.linalg.norm(axis)
    rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle_radians)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def make_cloud(points: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.copy())
    cloud.colors = o3d.utility.Vector3dVector(COLORS.copy())
    return cloud


def render_panel(
    renderer: rendering.OffscreenRenderer,
    points: np.ndarray,
    coordinate_frames: list[o3d.geometry.TriangleMesh],
) -> Image.Image:
    renderer.scene.clear_geometry()
    renderer.scene.set_background([0.98, 0.985, 0.995, 1.0])

    point_material = rendering.MaterialRecord()
    point_material.shader = "defaultUnlit"
    point_material.point_size = 13.0
    renderer.scene.add_geometry("nube", make_cloud(points), point_material)

    frame_material = rendering.MaterialRecord()
    frame_material.shader = "defaultLit"
    for index, frame in enumerate(coordinate_frames):
        renderer.scene.add_geometry(f"marco_{index}", frame, frame_material)

    bounds = renderer.scene.bounding_box
    center = bounds.get_center()
    extent = max(float(np.max(bounds.get_extent())), 0.8)
    direction = np.array([2.4, -3.2, 2.4], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eye = center + direction * extent * 2.8
    renderer.setup_camera(45.0, center, eye, [0.0, 0.0, 1.0])
    rendered = np.asarray(renderer.render_to_image())
    renderer.scene.clear_geometry()
    return Image.fromarray(rendered).convert("RGB")


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], label: str, font: ImageFont.ImageFont) -> None:
    draw.line([start, end], fill="#344054", width=4)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux, uy = dx / length, dy / length
    tip = end
    left = (int(end[0] - 13 * ux + 8 * uy), int(end[1] - 13 * uy - 8 * ux))
    right = (int(end[0] - 13 * ux - 8 * uy), int(end[1] - 13 * uy + 8 * ux))
    draw.polygon([tip, left, right], fill="#344054")
    text_box = draw.textbbox((0, 0), label, font=font)
    text_width = text_box[2] - text_box[0]
    x = (start[0] + end[0] - text_width) // 2
    y = (start[1] + end[1]) // 2 - 27
    draw.rounded_rectangle((x - 8, y - 3, x + text_width + 8, y + 25), radius=7, fill="#eef4ff")
    draw.text((x, y), label, fill="#101828", font=font)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("../../figuras/01-representacion-y-operaciones-basicas/2_Transformacion_Visualizacion.png"),
        help="ruta del PNG que se generará",
    )
    args = parser.parse_args()
    args.salida.parent.mkdir(parents=True, exist_ok=True)

    transform_ab = make_rigid_transform(
        np.array([1.0, 0.0, 0.0]), -np.pi / 2.0, np.array([1.0, 0.5, 0.2])
    )
    transform_bc = make_rigid_transform(
        np.array([0.0, 0.0, 1.0]), np.pi / 2.0, np.array([0.4, 0.1, 0.2])
    )
    transform_ac = transform_ab @ transform_bc
    points_b = (transform_bc[:3, :3] @ POINTS_C.T).T + transform_bc[:3, 3]
    points_a = (transform_ac[:3, :3] @ POINTS_C.T).T + transform_ac[:3, 3]

    frame_c = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.36)
    frame_b = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.36)
    frame_a = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.36)
    frame_c_in_a = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.30)
    frame_c_in_a.transform(transform_ac)

    renderer = rendering.OffscreenRenderer(520, 390)
    panels = [
        render_panel(renderer, POINTS_C, [frame_c]),
        render_panel(renderer, points_b, [frame_b]),
        render_panel(renderer, points_a, [frame_a, frame_c_in_a]),
    ]
    del renderer

    canvas = Image.new("RGB", (1740, 640), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(29)
    panel_font = load_font(23)
    body_font = load_font(17)
    small_font = load_font(15)
    draw.text((46, 28), "La misma nube expresada en tres marcos", fill="#101828", font=title_font)
    draw.text((48, 72), "Transformaciones rígidas compuestas · mano derecha · metros", fill="#475467", font=body_font)

    panel_x = [40, 610, 1180]
    panel_titles = ["1 · Sensor C", "2 · Robot B", "3 · Mundo A"]
    panel_notes = ["puntos en coordenadas C", "T_BC · puntos en B", "T_AC · nube en A; ejes C transformados"]
    for x, title, note, panel in zip(panel_x, panel_titles, panel_notes, panels):
        draw.rounded_rectangle((x, 116, x + 520, 588), radius=14, fill="#f8fafc", outline="#d0d5dd", width=2)
        draw.text((x + 18, 130), title, fill="#101828", font=panel_font)
        draw.text((x + 18, 164), note, fill="#475467", font=small_font)
        canvas.paste(panel, (x, 184))
    draw_arrow(draw, (555, 355), (600, 355), "T_BC", small_font)
    draw_arrow(draw, (1125, 355), (1170, 355), "T_AB", small_font)
    draw.text((47, 608), "Puntos sintéticos de la práctica; no son una captura de sensor. Ejes: X rojo, Y verde, Z azul.", fill="#475467", font=small_font)
    canvas.save(args.salida, format="PNG", optimize=True)
    print(f"Imagen escrita: {args.salida.resolve()} ({canvas.width} × {canvas.height})")


if __name__ == "__main__":
    main()
