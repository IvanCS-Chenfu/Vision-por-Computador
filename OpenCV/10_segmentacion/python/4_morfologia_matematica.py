#!/usr/bin/env python3
"""Explora escala morfológica, cambio de medidas y lectura de operaciones binarias."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ELEMENTS = {
    "rectangulo": cv2.MORPH_RECT,
    "cruz": cv2.MORPH_CROSS,
    "elipse": cv2.MORPH_ELLIPSE,
}
SIZES = (3, 7, 15)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def make_mask() -> np.ndarray:
    """Máscara sintética con ruido, cavidad, trazos finos y objetos cercanos."""
    mask = np.zeros((300, 520), dtype=np.uint8)
    cv2.rectangle(mask, (32, 32), (180, 160), 255, -1)
    cv2.circle(mask, (92, 92), 20, 0, -1)
    cv2.circle(mask, (139, 92), 5, 0, -1)
    cv2.line(mask, (180, 95), (218, 95), 255, 5)
    cv2.circle(mask, (294, 78), 27, 255, -1)
    cv2.circle(mask, (360, 78), 27, 255, -1)
    cv2.line(mask, (250, 178), (394, 178), 255, 3)
    cv2.rectangle(mask, (254, 211), (269, 225), 255, -1)
    for center in ((447, 50), (470, 72), (445, 105), (487, 125), (425, 157)):
        cv2.circle(mask, center, 2, 255, -1)
    return mask


def make_concave_shape() -> np.ndarray:
    mask = np.zeros((180, 220), dtype=np.uint8)
    polygon = np.array(((25, 25), (190, 25), (190, 65), (120, 65),
                        (120, 125), (190, 125), (190, 160), (25, 160)))
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def get_element(shape: str, size: int) -> np.ndarray:
    return cv2.getStructuringElement(ELEMENTS[shape], (size, size))


def measure(mask: np.ndarray) -> tuple[int, float, int]:
    area = int(cv2.countNonZero(mask))
    component_count, _ = cv2.connectedComponents(mask, connectivity=8)
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    return area, perimeter, component_count - 1


def operations(mask: np.ndarray) -> dict[tuple[str, str, int], np.ndarray]:
    result: dict[tuple[str, str, int], np.ndarray] = {}
    for shape in ELEMENTS:
        for size in SIZES:
            element = get_element(shape, size)
            result[("apertura", shape, size)] = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element)
            result[("cierre", shape, size)] = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, element)
    for operation, cv_operation in (("erosion", cv2.MORPH_ERODE), ("dilatacion", cv2.MORPH_DILATE)):
        for size in SIZES:
            result[(operation, "elipse", size)] = cv2.morphologyEx(mask, cv_operation, get_element("elipse", size))
    result[("gradiente", "elipse", 5)] = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, get_element("elipse", 5))
    return result


def tile(title: str, image: np.ndarray, width: int = 300, height: int = 230) -> np.ndarray:
    if image.ndim == 2:
        shown = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        shown = image.copy()
    scale = min((width - 18) / shown.shape[1], (height - 50) / shown.shape[0])
    size = (max(1, round(shown.shape[1] * scale)), max(1, round(shown.shape[0] * scale)))
    shown = cv2.resize(shown, size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), (29, 36, 45), dtype=np.uint8)
    cv2.putText(canvas, title, (9, 23), FONT, 0.43, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - shown.shape[1]) // 2
    y = 35 + (height - 39 - shown.shape[0]) // 2
    canvas[y : y + shown.shape[0], x : x + shown.shape[1]] = shown
    return canvas


def save_grid(tiles: list[np.ndarray], columns: int, path: Path) -> None:
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        while len(row) < columns:
            row.append(np.full_like(tiles[0], (29, 36, 45)))
        rows.append(np.hstack(row))
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(f"No se pudo guardar la figura: {path}")


def comparison_figure(mask: np.ndarray, results: dict[tuple[str, str, int], np.ndarray], path: Path) -> None:
    selections = [
        ("Entrada", mask),
        ("Erosion elipse 3", results[("erosion", "elipse", 3)]),
        ("Erosion elipse 7", results[("erosion", "elipse", 7)]),
        ("Dilatacion elipse 7", results[("dilatacion", "elipse", 7)]),
        ("Apertura cruz 3", results[("apertura", "cruz", 3)]),
        ("Apertura elipse 7", results[("apertura", "elipse", 7)]),
        ("Apertura rectangulo 15", results[("apertura", "rectangulo", 15)]),
        ("Cierre cruz 3", results[("cierre", "cruz", 3)]),
        ("Cierre elipse 7", results[("cierre", "elipse", 7)]),
        ("Cierre elipse 15", results[("cierre", "elipse", 15)]),
        ("Cierre rectangulo 15", results[("cierre", "rectangulo", 15)]),
        ("Gradiente elipse 5", results[("gradiente", "elipse", 5)]),
    ]
    save_grid([tile(title, image) for title, image in selections], 3, path)


def morphological_skeleton(mask: np.ndarray) -> tuple[np.ndarray, int]:
    remaining = mask.copy()
    skeleton = np.zeros_like(mask)
    element = get_element("cruz", 3)
    layers = 0
    while cv2.countNonZero(remaining):
        eroded = cv2.erode(remaining, element)
        opened = cv2.dilate(eroded, element)
        residue = cv2.subtract(remaining, opened)
        skeleton = cv2.bitwise_or(skeleton, residue)
        remaining = eroded
        layers += 1
    return skeleton, layers


def advanced_figure(path: Path) -> tuple[int, int, int]:
    pattern = np.zeros((25, 25), dtype=np.uint8)
    cv2.line(pattern, (4, 12), (20, 12), 255, 1)
    cv2.line(pattern, (12, 4), (12, 20), 255, 1)
    hitmiss_kernel = np.array(((0, 0, 0), (-1, 1, 1), (0, 0, 0)), dtype=np.int32)
    hitmiss = cv2.morphologyEx(pattern, cv2.MORPH_HITMISS, hitmiss_kernel)

    skeleton_input = np.zeros((190, 220), dtype=np.uint8)
    cv2.rectangle(skeleton_input, (35, 25), (78, 164), 255, -1)
    cv2.rectangle(skeleton_input, (78, 55), (187, 98), 255, -1)
    skeleton, layers = morphological_skeleton(skeleton_input)

    concave = make_concave_shape()
    contours, _ = cv2.findContours(concave.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(contours[0])
    hull_mask = np.zeros_like(concave)
    cv2.fillConvexPoly(hull_mask, hull, 255)
    hull_overlay = cv2.cvtColor(concave, cv2.COLOR_GRAY2BGR)
    added = (hull_mask > 0) & (concave == 0)
    hull_overlay[added] = (70, 180, 245)
    cv2.drawContours(hull_overlay, [hull], -1, (40, 220, 100), 2)

    save_grid([
        tile("Patron de entrada", pattern),
        tile(f"Hit-or-miss: {cv2.countNonZero(hitmiss)} coincidencias", hitmiss),
        tile("Forma binaria", skeleton_input),
        tile(f"Esqueleto morfologico ({layers} capas)", skeleton),
        tile("Concavidad y envolvente convexa", hull_overlay),
    ], 3, path)
    return cv2.countNonZero(hitmiss), cv2.countNonZero(skeleton), cv2.countNonZero(hull_mask) - cv2.countNonZero(concave)


def animation_frame(mask: np.ndarray, output: np.ndarray, processed: np.ndarray,
                    current: tuple[int, int] | None, element: np.ndarray, label: str, rule: str) -> Image.Image:
    cell = 28
    origin_y = 78
    canvas = Image.new("RGB", (780, 390), (247, 249, 251))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((34, 24), label, fill=(28, 38, 48), font=font)
    draw.text((34, 48), "Input: blue=foreground; orange cells=active element", fill=(56, 68, 80), font=font)
    draw.text((438, 48), "Output: green=1; gray=0; red=current pixel", fill=(56, 68, 80), font=font)
    left_x, right_x = 34, 440
    for row in range(mask.shape[0]):
        for col in range(mask.shape[1]):
            color = (54, 153, 196) if mask[row, col] else (229, 233, 237)
            x1, y1 = left_x + col * cell, origin_y + row * cell
            draw.rectangle((x1, y1, x1 + cell - 2, y1 + cell - 2), fill=color, outline=(175, 184, 192))
            if processed[row, col]:
                result_color = (53, 166, 112) if output[row, col] else (208, 214, 219)
            else:
                result_color = (239, 241, 243)
            ox, oy = right_x + col * cell, origin_y + row * cell
            draw.rectangle((ox, oy, ox + cell - 2, oy + cell - 2), fill=result_color, outline=(175, 184, 192))
            if processed[row, col]:
                draw.text((ox + 9, oy + 8), "1" if output[row, col] else "0", fill=(255, 255, 255) if output[row, col] else (80, 90, 100), font=font)
    if current is not None:
        row, col = current
        for kernel_row, kernel_col in zip(*np.nonzero(element)):
            x1 = left_x + (col + int(kernel_col) - 1) * cell
            y1 = origin_y + (row + int(kernel_row) - 1) * cell
            draw.rectangle((x1, y1, x1 + cell - 2, y1 + cell - 2), outline=(232, 142, 36), width=3)
        ox, oy = right_x + col * cell, origin_y + row * cell
        draw.rectangle((ox, oy, ox + cell - 2, oy + cell - 2), outline=(218, 92, 54), width=3)
    draw.text((34, 348), rule, fill=(28, 38, 48), font=font)
    draw.text((34, 368), "The kernel scans left-to-right, top-to-bottom; border pixels are excluded in this toy grid.", fill=(75, 85, 95), font=font)
    return canvas


def write_animation(path: Path) -> None:
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[2:7, 2:7] = 255
    mask[1, 3:6] = 255
    mask[4, 6] = 0
    element = get_element("cruz", 3)
    frames: list[Image.Image] = []
    for operation, label, rule in (
        (cv2.erode, "EROSION", "Keep an output pixel only when every active kernel position overlaps foreground."),
        (cv2.dilate, "DILATION", "Keep an output pixel when at least one active kernel position overlaps foreground."),
    ):
        result = operation(mask, element, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        partial = np.zeros_like(mask)
        processed = np.zeros_like(mask, dtype=bool)
        for row in range(1, mask.shape[0] - 1):
            for col in range(1, mask.shape[1] - 1):
                partial[row, col] = result[row, col]
                processed[row, col] = True
                frames.append(animation_frame(mask, partial, processed, (row, col), element, label, rule))
        frames.append(animation_frame(mask, partial, processed, None, element, f"{label} - RESULT", rule))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=70,
                   loop=0, disposal=2, optimize=True)


def run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    mask = make_mask()
    results = operations(mask)
    comparison_figure(mask, results, output_dir / "4_Comparativa_Morfologia.png")
    hit_count, skeleton_pixels, hull_added = advanced_figure(output_dir / "4_HitMiss_Esqueleto_Envolvente.png")
    write_animation(output_dir / "4_Erosion_Dilatacion_PasoAPaso.gif")

    csv_path = output_dir / "4_metricas_morfologia.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("operacion", "elemento", "tamano", "area_pixeles", "perimetro_px", "componentes_8"))
        baseline = measure(mask)
        writer.writerow(("entrada", "ninguno", 0, baseline[0], f"{baseline[1]:.2f}", baseline[2]))
        for (operation, shape, size), result in sorted(results.items()):
            area, perimeter, components = measure(result)
            writer.writerow((operation, shape, size, area, f"{perimeter:.2f}", components))

    baseline = measure(mask)
    print(f"Entrada: area={baseline[0]} px, perimetro={baseline[1]:.2f} px, componentes8={baseline[2]}")
    for key in (("apertura", "cruz", 3), ("apertura", "elipse", 7), ("apertura", "rectangulo", 15),
                ("cierre", "cruz", 3), ("cierre", "elipse", 7), ("cierre", "elipse", 15),
                ("gradiente", "elipse", 5)):
        area, perimeter, components = measure(results[key])
        print(f"{key[0]} {key[1]} {key[2]}: area={area}, perimetro={perimeter:.2f}, componentes8={components}")
    print(f"Hit-or-miss: {hit_count} coincidencias; esqueleto: {skeleton_pixels} pixeles; hull: {hull_added} px añadidos")
    print(f"Figuras, animacion y CSV: {output_dir}")


def main() -> None:
    project_dir = Path(__file__).resolve().parents[2]
    default_output = (project_dir / "assets" / "10_segmentacion" if (project_dir / "assets").is_dir()
                      else project_dir / "Figuras" / "4_Segmentacion_Y_Descripcion_De_Regiones")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
