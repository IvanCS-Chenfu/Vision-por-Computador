#!/usr/bin/env python3
"""Demuestra conectividad, máscaras, ROI y tratamiento de bordes."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def make_diagonal_components() -> np.ndarray:
    """Crea dos bloques que solo se tocan por una esquina."""
    binary = np.zeros((9, 13), dtype=np.uint8)
    binary[2:4, 2:4] = 255
    binary[4:6, 4:6] = 255
    return binary


def label_components(binary: np.ndarray, connectivity: int) -> tuple[np.ndarray, int]:
    count, labels = cv2.connectedComponents(binary, connectivity=connectivity)
    return labels, count - 1  # La etiqueta cero corresponde al fondo.


def render_binary_grid(binary: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
    cell = 42
    margin = 30
    height, width = binary.shape
    grid = np.full((margin + height * cell + 2, margin + width * cell + 2, 3), 248, dtype=np.uint8)
    colors = {
        0: (230, 230, 230),
        1: (220, 130, 45),
        2: (70, 180, 95),
        3: (190, 100, 190),
    }

    for row in range(height):
        for col in range(width):
            value = int(binary[row, col] > 0)
            color = (45, 50, 55) if value else (250, 250, 250)
            if labels is not None and value:
                color = colors.get(int(labels[row, col]), (65, 155, 210))
            x0, y0 = margin + col * cell, margin + row * cell
            cv2.rectangle(grid, (x0, y0), (x0 + cell, y0 + cell), color, -1)
            cv2.rectangle(grid, (x0, y0), (x0 + cell, y0 + cell), (165, 170, 175), 1)
    cv2.putText(grid, "x = columna", (margin, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 45, 55), 1, cv2.LINE_AA)
    cv2.putText(grid, "y = fila", (2, margin + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (35, 45, 55), 1, cv2.LINE_AA)
    return grid


def make_scene_and_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scene = np.full((320, 440, 3), (236, 239, 242), dtype=np.uint8)
    mask_a = np.zeros(scene.shape[:2], dtype=np.uint8)
    mask_b = np.zeros(scene.shape[:2], dtype=np.uint8)

    cv2.ellipse(mask_a, (174, 160), (88, 72), -12, 0, 360, 255, -1)
    cv2.rectangle(mask_b, (215, 91), (362, 232), 255, -1)
    scene[mask_a > 0] = (70, 125, 225)
    scene[mask_b > 0] = (80, 205, 190)
    scene[(mask_a > 0) & (mask_b > 0)] = (190, 80, 170)

    # Ejes de imagen: el origen está arriba a la izquierda; x crece a la derecha y y hacia abajo.
    cv2.arrowedLine(scene, (18, 296), (82, 296), (45, 45, 45), 2, tipLength=0.15)
    cv2.arrowedLine(scene, (18, 296), (18, 238), (45, 45, 45), 2, tipLength=0.15)
    cv2.putText(scene, "x / columna", (84, 301), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (35, 40, 45), 1, cv2.LINE_AA)
    cv2.putText(scene, "y / fila", (22, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (35, 40, 45), 1, cv2.LINE_AA)
    return scene, mask_a, mask_b


def make_panel(image: np.ndarray, title: str, *, mask: bool = False, size: tuple[int, int] = (250, 205)) -> np.ndarray:
    width, height = size
    if mask:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    resized = cv2.resize(image, (width, height - 31), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA)
    panel = np.full((height, width, 3), 250, dtype=np.uint8)
    panel[31:, :] = resized
    cv2.putText(panel, title, (7, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (28, 38, 48), 1, cv2.LINE_AA)
    return panel


def make_connectivity_figure(output_path: Path) -> tuple[int, int]:
    binary = make_diagonal_components()
    labels4, components4 = label_components(binary, connectivity=4)
    labels8, components8 = label_components(binary, connectivity=8)
    assert components4 == 2 and components8 == 1, (components4, components8)

    panels = [
        make_panel(render_binary_grid(binary), "Mascara: bloques diagonales", size=(310, 445)),
        make_panel(render_binary_grid(binary, labels4), f"Componentes con 4: {components4}", size=(310, 445)),
        make_panel(render_binary_grid(binary, labels8), f"Componentes con 8: {components8}", size=(310, 445)),
    ]
    write_image(output_path, np.hstack(panels))
    return components4, components8


def make_masks_figure(output_path: Path) -> tuple[int, int, int]:
    scene, mask_a, mask_b = make_scene_and_masks()
    intersection = cv2.bitwise_and(mask_a, mask_b)
    union = cv2.bitwise_or(mask_a, mask_b)
    outside_a = cv2.bitwise_not(mask_a)
    assert np.count_nonzero(intersection) > 0
    assert np.count_nonzero(union) > max(np.count_nonzero(mask_a), np.count_nonzero(mask_b))

    panels = [
        make_panel(scene, "Escena A y B"),
        make_panel(mask_a, "Mascara A", mask=True),
        make_panel(mask_b, "Mascara B", mask=True),
        make_panel(intersection, "A AND B: interseccion", mask=True),
        make_panel(union, "A OR B: union", mask=True),
        make_panel(outside_a, "NOT A: complemento", mask=True),
    ]
    figure = np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))
    write_image(output_path, figure)
    return int(np.count_nonzero(mask_a)), int(np.count_nonzero(mask_b)), int(np.count_nonzero(intersection))


def make_roi_figure(output_path: Path) -> tuple[tuple[int, int], tuple[int, int]]:
    scene, _, _ = make_scene_and_masks()
    x0, y0, width, height = 130, 72, 220, 172
    local_point = (52, 48)  # (u, v) = (columna local, fila local).
    global_point = (x0 + local_point[0], y0 + local_point[1])
    crop = scene[y0 : y0 + height, x0 : x0 + width]
    assert crop.shape[:2] == (height, width)
    assert np.array_equal(crop[local_point[1], local_point[0]], scene[global_point[1], global_point[0]])

    annotated = scene.copy()
    cv2.rectangle(annotated, (x0, y0), (x0 + width - 1, y0 + height - 1), (20, 20, 20), 3)
    cv2.circle(annotated, global_point, 7, (15, 15, 245), -1)
    cv2.putText(annotated, "ROI x=130, y=72, w=220, h=172", (x0, y0 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)

    roi_mask = np.zeros(scene.shape[:2], dtype=np.uint8)
    roi_mask[y0 : y0 + height, x0 : x0 + width] = 255
    masked_scene = cv2.bitwise_and(scene, scene, mask=roi_mask)

    crop_marked = crop.copy()
    cv2.circle(crop_marked, local_point, 7, (15, 15, 245), -1)
    panels = [
        make_panel(annotated, "ROI en imagen original", size=(300, 235)),
        make_panel(masked_scene, "Mascara ROI: conserva el marco", size=(300, 235)),
        make_panel(crop_marked, "Recorte: punto local (52, 48)", size=(300, 235)),
    ]
    write_image(output_path, np.hstack(panels))
    return global_point, local_point


def render_neighborhood(values: np.ndarray, title: str) -> np.ndarray:
    cell, margin = 92, 12
    canvas = np.full((margin * 2 + 3 * cell + 34, margin * 2 + 3 * cell, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, title, (margin, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 40, 50), 1, cv2.LINE_AA)
    for row in range(3):
        for col in range(3):
            x0, y0 = margin + col * cell, margin + 34 + row * cell
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), (225, 230, 235), -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), (125, 135, 145), 1)
            cv2.putText(canvas, str(int(values[row, col])), (x0 + 26, y0 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 40, 50), 2, cv2.LINE_AA)
    return canvas


def make_border_figure(output_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    image = np.array(
        [
            [20, 80, 140],
            [160, 220, 40],
            [100, 180, 240],
        ],
        dtype=np.uint8,
    )
    padded = {
        "Constant (0)": cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
        "Replicate": cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REPLICATE),
        "Reflect-101": cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REFLECT_101),
    }
    # Ventana 3x3 centrada en (x=1, y=0), el píxel central del borde superior.
    neighborhoods = {name: padded_image[0:3, 1:4] for name, padded_image in padded.items()}
    assert len({tuple(values.ravel()) for values in neighborhoods.values()}) == 3
    panels = [render_neighborhood(values, name) for name, values in neighborhoods.items()]
    write_image(output_path, np.hstack(panels))
    return neighborhoods["Constant (0)"], neighborhoods["Replicate"], neighborhoods["Reflect-101"]


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"No se pudo guardar la imagen: {path}")


def main() -> int:
    script_root = Path(__file__).resolve().parents[2]
    if script_root.name == "OpenCV":
        default_output = script_root / "assets" / "05_color_histogramas"
    else:
        default_output = script_root / "Figuras" / "2_Fundamentos_De_Analisis_De_Imagenes"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output, help="Carpeta de salida para las figuras.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    components4, components8 = make_connectivity_figure(args.output_dir / "2_Conectividad_4_y_8.png")
    area_a, area_b, area_intersection = make_masks_figure(args.output_dir / "2_Mascaras_Logicas.png")
    global_point, local_point = make_roi_figure(args.output_dir / "2_ROI_Coordenadas.png")
    make_border_figure(args.output_dir / "2_Tratamiento_del_Borde.png")

    print(f"Figuras guardadas en: {args.output_dir}")
    print(f"Componentes diagonales: 4-conectividad={components4}; 8-conectividad={components8}.")
    print(f"Mascara A={area_a} pixeles; B={area_b}; interseccion={area_intersection}.")
    print(f"Punto local {local_point} en la ROI corresponde al punto global {global_point}.")
    print("Los modos de borde comparan vecindades; el resultado de un filtro depende de esa decision.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
