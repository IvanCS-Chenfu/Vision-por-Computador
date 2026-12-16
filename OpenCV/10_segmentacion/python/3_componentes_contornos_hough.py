#!/usr/bin/env python3
"""Compara etiquetas de componentes, contornos jerárquicos y primitivas Hough."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def make_region_mask() -> np.ndarray:
    mask = np.zeros((300, 440), dtype=np.uint8)
    cv2.rectangle(mask, (35, 45), (145, 145), 255, -1)
    cv2.circle(mask, (255, 95), 58, 255, -1)
    cv2.circle(mask, (255, 95), 25, 0, -1)
    # Dos cuadrados que solo se tocan en diagonal: uno bajo conectividad 8.
    cv2.rectangle(mask, (65, 205), (104, 244), 255, -1)
    cv2.rectangle(mask, (104, 244), (143, 283), 255, -1)
    return mask


def make_hough_image() -> np.ndarray:
    image = np.full((300, 440), 238, dtype=np.uint8)
    # Líneas con pequeñas interrupciones para enseñar que Hough puede reunir evidencia fragmentada.
    cv2.line(image, (35, 75), (205, 75), 25, 3)
    cv2.line(image, (35, 75), (104, 75), 238, 3)
    cv2.line(image, (118, 75), (205, 75), 25, 3)
    cv2.line(image, (55, 215), (195, 115), 25, 3)
    cv2.line(image, (258, 52), (258, 105), 25, 3)
    cv2.line(image, (258, 115), (258, 184), 25, 3)
    cv2.circle(image, (345, 90), 40, 25, 3, cv2.LINE_AA)
    cv2.circle(image, (345, 215), 28, 25, 3, cv2.LINE_AA)
    # Textura débil para que no todo el borde sea ideal.
    yy, xx = np.indices(image.shape, dtype=np.float32)
    texture = 1.2 * np.sin(xx * 0.13 + yy * 0.07)
    return np.clip(np.rint(image.astype(np.float32) + texture), 0, 255).astype(np.uint8)


def component_colors(labels: np.ndarray) -> np.ndarray:
    colors = np.zeros((*labels.shape, 3), dtype=np.uint8)
    palette = ((60, 170, 235), (75, 205, 120), (225, 145, 70), (190, 100, 210), (70, 200, 200))
    for label in np.unique(labels):
        if label:
            colors[labels == label] = palette[(int(label) - 1) % len(palette)]
    return colors


def tile(title: str, image: np.ndarray, width: int = 430, height: int = 335) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = min((width - 20) / image.shape[1], (height - 58) / image.shape[0])
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    shown = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), (29, 36, 45), dtype=np.uint8)
    cv2.putText(canvas, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - shown.shape[1]) // 2
    y = 44 + (height - 48 - shown.shape[0]) // 2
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


def run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    mask = make_region_mask()
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    contours, hierarchy = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    colored = component_colors(labels)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        cx, cy = centroids[label]
        cv2.rectangle(colored, (x, y), (x + width - 1, y + height - 1), (245, 245, 245), 1)
        cv2.putText(colored, str(label), (round(cx) - 5, round(cy) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 25, 30), 2, cv2.LINE_AA)
    contour_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_view, contours, -1, (40, 210, 250), 2)
    if hierarchy is not None:
        for index, contour in enumerate(contours):
            moment = cv2.moments(contour)
            if moment["m00"]:
                cx = round(moment["m10"] / moment["m00"])
                cy = round(moment["m01"] / moment["m00"])
                cv2.putText(contour_view, str(index), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 20, 25), 2, cv2.LINE_AA)
    save_grid([
        tile("Mascara binaria", mask),
        tile("Componentes conectados (conectividad 8)", colored),
        tile("Contornos RETR_TREE (indice por frontera)", contour_view),
    ], 2, output_dir / "3_Componentes_Y_Contornos.png")

    gray = make_hough_image()
    edges = cv2.Canny(gray, 55, 135)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=28, minLineLength=42, maxLineGap=16)
    lines_view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    line_rows: list[tuple[int, int, int, int]] = []
    if lines is not None:
        line_rows = [tuple(int(v) for v in line[0]) for line in lines]
        for x1, y1, x2, y2 in line_rows:
            cv2.line(lines_view, (x1, y1), (x2, y2), (40, 60, 245), 2, cv2.LINE_AA)

    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=45,
                               param1=110, param2=27, minRadius=20, maxRadius=50)
    circles_view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    circle_rows: list[tuple[int, int, int]] = []
    if circles is not None:
        circle_rows = [tuple(int(round(v)) for v in circle) for circle in circles[0]]
        for x, y, radius in circle_rows:
            cv2.circle(circles_view, (x, y), radius, (40, 210, 100), 2, cv2.LINE_AA)
            cv2.circle(circles_view, (x, y), 2, (245, 60, 60), 2, cv2.LINE_AA)
    save_grid([
        tile("Imagen de entrada", gray),
        tile("Evidencia de borde: Canny", edges),
        tile(f"HoughLinesP: {len(line_rows)} segmentos", lines_view),
        tile(f"HoughCircles: {len(circle_rows)} circulos", circles_view),
    ], 2, output_dir / "3_Hough_Lineas_Y_Circulos.png")

    with (output_dir / "3_medidas_componentes_hough.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("tipo", "id", "x_o_x1", "y_o_y1", "ancho_o_delta_x", "alto_o_delta_y", "area_o_radio", "perimetro", "centroide_x", "centroide_y", "relacion"))
        for label in range(1, count):
            x, y, width, height, area = (int(value) for value in stats[label])
            cx, cy = (float(value) for value in centroids[label])
            writer.writerow(("componente", label, x, y, width, height, area, "", f"{cx:.2f}", f"{cy:.2f}", ""))
        if hierarchy is not None:
            for index, contour in enumerate(contours):
                parent = int(hierarchy[0, index, 3])
                x, y, width, height = (int(value) for value in cv2.boundingRect(contour))
                moment = cv2.moments(contour)
                cx = moment["m10"] / moment["m00"] if moment["m00"] else float("nan")
                cy = moment["m01"] / moment["m00"] if moment["m00"] else float("nan")
                writer.writerow(("contorno", index, x, y, width, height, f"{cv2.contourArea(contour):.1f}",
                                 f"{cv2.arcLength(contour, True):.1f}", f"{cx:.2f}", f"{cy:.2f}", f"padre={parent}"))
        for index, (x1, y1, x2, y2) in enumerate(line_rows):
            writer.writerow(("linea_hough", index, x1, y1, x2 - x1, y2 - y1, "", "", "", "", "segmento; extremo final x2 y2"))
        for index, (x, y, radius) in enumerate(circle_rows):
            writer.writerow(("circulo_hough", index, x, y, "", "", radius, "", x, y, "centro y radio"))

    print(f"Componentes de primer plano (conectividad 8): {count - 1}")
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        cx, cy = centroids[label]
        print(f"  {label}: área={area}, bbox=({x},{y},{width},{height}), centroide=({cx:.2f},{cy:.2f})")
    print(f"Contornos (incluye frontera interior): {len(contours)}")
    if hierarchy is not None:
        for index, item in enumerate(hierarchy[0]):
            contour = contours[index]
            x, y, width, height = cv2.boundingRect(contour)
            moment = cv2.moments(contour)
            center = (moment["m10"] / moment["m00"], moment["m01"] / moment["m00"]) if moment["m00"] else (float("nan"), float("nan"))
            print(f"  {index}: area={cv2.contourArea(contour):.1f}, perimetro={cv2.arcLength(contour, True):.1f}, "
                  f"bbox=({x},{y},{width},{height}), centroide=({center[0]:.2f},{center[1]:.2f}), padre={int(item[3])}")
    print(f"Segmentos Hough: {len(line_rows)}; círculos Hough: {len(circle_rows)}")
    print(f"Figuras y CSV: {output_dir}")


def main() -> None:
    project_dir = Path(__file__).resolve().parents[2]
    if (project_dir / "assets").is_dir():
        default_output = project_dir / "assets" / "10_segmentacion"
    else:
        default_output = project_dir / "Figuras" / "4_Segmentacion_Y_Descripcion_De_Regiones"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
