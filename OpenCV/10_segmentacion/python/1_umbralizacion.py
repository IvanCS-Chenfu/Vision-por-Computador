#!/usr/bin/env python3
"""Compara umbrales de intensidad y color en escenas sintéticas reproducibles."""

from __future__ import annotations

import argparse
import csv
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Scene:
    gray: np.ndarray
    gray_reference: np.ndarray
    color: np.ndarray
    color_reference: np.ndarray


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float
    iou: float
    false_positive_percent: float


def make_scenes(height: int = 240, width: int = 320) -> Scene:
    """Construye una escena gris con gradiente y una escena de color con sombra."""
    x_gradient = np.linspace(72, 190, width, dtype=np.float32)[None, :]
    y_texture = 2.0 * np.sin(np.linspace(0, 8 * np.pi, height, dtype=np.float32))[:, None]
    gray = np.broadcast_to(x_gradient, (height, width)).copy() + y_texture
    gray_reference = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(gray_reference, (70, 70), (105, 170), 255, -1)
    cv2.circle(gray_reference, (220, 120), 27, 255, -1)
    gray[gray_reference > 0] = 48
    gray = np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    # La escena HSV facilita controlar brillo/saturación y luego se muestra en BGR.
    hsv = np.zeros((height, width, 3), dtype=np.uint8)
    hsv[:, :, 0] = 92  # fondo cian azulado
    hsv[:, :, 1] = 105
    hsv[:, :, 2] = np.tile(np.linspace(95, 190, width, dtype=np.uint8), (height, 1))
    color_reference = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(color_reference, (118, 120), 62, 255, -1)
    hsv[color_reference > 0] = (2, 220, 210)
    # Sombra sobre una parte del objeto: baja saturación y valor.
    shadow = np.zeros_like(color_reference)
    cv2.ellipse(shadow, (118, 91), (55, 24), 0, 180, 360, 255, -1)
    shaded_target = (shadow > 0) & (color_reference > 0)
    hsv[shaded_target] = (2, 100, 105)
    # Distractor rojo: un rango de color no puede distinguirlo del objeto objetivo.
    cv2.rectangle(hsv, (226, 72), (287, 167), (2, 220, 210), -1)
    color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return Scene(gray, gray_reference, color, color_reference)


def binary_metrics(predicted: np.ndarray, reference: np.ndarray) -> Scores:
    pred = predicted > 0
    truth = reference > 0
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    false_positive_percent = 100.0 * fp / max(int(np.count_nonzero(~truth)), 1)
    return Scores(precision, recall, f1, iou, false_positive_percent)


def error_overlay(image: np.ndarray, predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    shown = image.copy()
    if shown.ndim == 2:
        shown = cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
    pred, truth = predicted > 0, reference > 0
    shown[truth & pred] = (40, 190, 40)  # acierto
    shown[truth & ~pred] = (30, 50, 230)  # falso negativo
    shown[~truth & pred] = (0, 190, 255)  # falso positivo
    return shown


def panel(title: str, image: np.ndarray, width: int = 330, height: int = 260) -> np.ndarray:
    shown = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    scale = min((width - 18) / shown.shape[1], (height - 58) / shown.shape[0])
    size = (max(1, int(shown.shape[1] * scale)), max(1, int(shown.shape[0] * scale)))
    shown = cv2.resize(shown, size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), (28, 35, 44), dtype=np.uint8)
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    cv2.putText(canvas, ascii_title, (9, 23), FONT, 0.43, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - shown.shape[1]) // 2
    y = 39 + (height - 45 - shown.shape[0]) // 2
    canvas[y : y + shown.shape[0], x : x + shown.shape[1]] = shown
    return canvas


def save_grid(tiles: list[np.ndarray], columns: int, path: Path) -> None:
    rows = []
    for i in range(0, len(tiles), columns):
        row = tiles[i : i + columns]
        while len(row) < columns:
            row.append(np.full_like(tiles[0], (28, 35, 44)))
        rows.append(np.hstack(row))
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(f"No se pudo guardar la figura: {path}")


def intensity_results(scene: Scene) -> list[tuple[str, np.ndarray, Scores]]:
    fixed_value = 90
    _, fixed = cv2.threshold(scene.gray, fixed_value, 255, cv2.THRESH_BINARY_INV)
    otsu_value, otsu = cv2.threshold(scene.gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    adaptive_mean = cv2.adaptiveThreshold(
        scene.gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 61, 4
    )
    adaptive_gaussian = cv2.adaptiveThreshold(
        scene.gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 61, 4
    )
    masks = [
        (f"Global fijo T={fixed_value}", fixed),
        (f"Otsu T={otsu_value:.0f}", otsu),
        ("Adaptativo media 61x61 C=4", adaptive_mean),
        ("Adaptativo gauss. 61x61 C=4", adaptive_gaussian),
    ]
    return [(name, mask, binary_metrics(mask, scene.gray_reference)) for name, mask in masks]


def color_result(scene: Scene) -> tuple[np.ndarray, Scores]:
    hsv = cv2.cvtColor(scene.color, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 70, 50], dtype=np.uint8)
    upper = np.array([10, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    return mask, binary_metrics(mask, scene.color_reference)


def histogram_panel(image: np.ndarray, otsu_value: float, fixed_value: int) -> np.ndarray:
    histogram = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
    canvas = np.full((260, 330, 3), (28, 35, 44), dtype=np.uint8)
    plot = np.full((195, 300, 3), (245, 245, 245), dtype=np.uint8)
    normalized = cv2.normalize(histogram, None, 0, 180, cv2.NORM_MINMAX).ravel()
    points = np.column_stack((np.arange(256), 185 - normalized.astype(np.int32)))
    cv2.polylines(plot, [points.astype(np.int32)], False, (60, 75, 90), 1, cv2.LINE_AA)
    for value, color in ((fixed_value, (0, 145, 240)), (int(otsu_value), (210, 70, 50))):
        x = int(value * 299 / 255)
        cv2.line(plot, (x, 0), (x, 190), color, 2)
    cv2.putText(canvas, "Histograma: umbral fijo vs Otsu", (9, 23), FONT, 0.43, (240, 244, 247), 1, cv2.LINE_AA)
    canvas[42:237, 15:315] = cv2.resize(plot, (300, 195), interpolation=cv2.INTER_AREA)
    cv2.putText(canvas, f"T fijo={fixed_value}   Otsu={otsu_value:.0f}", (28, 253), FONT, 0.45, (240, 244, 247), 1, cv2.LINE_AA)
    return canvas


def write_metrics(path: Path, gray_results: list[tuple[str, np.ndarray, Scores]], color_scores: Scores) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("metodo", "precision", "recall", "f1", "iou", "falsos_positivos_pct"))
        for name, _mask, score in gray_results:
            writer.writerow((name, score.precision, score.recall, score.f1, score.iou, score.false_positive_percent))
        writer.writerow(("HSV inRange objeto rojo", color_scores.precision, color_scores.recall, color_scores.f1, color_scores.iou, color_scores.false_positive_percent))


def print_metrics(gray_results: list[tuple[str, np.ndarray, Scores]], color_scores: Scores) -> None:
    print("Método                         Precisión  Recall    F1     IoU   FP %")
    for name, _mask, score in gray_results:
        print(f"{name:<30} {score.precision:>7.3f}  {score.recall:>6.3f}  {score.f1:>5.3f}  {score.iou:>5.3f}  {score.false_positive_percent:>5.2f}")
    print(f"{'HSV inRange objeto rojo':<30} {color_scores.precision:>7.3f}  {color_scores.recall:>6.3f}  {color_scores.f1:>5.3f}  {color_scores.iou:>5.3f}  {color_scores.false_positive_percent:>5.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Carpeta para las figuras y el CSV")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.output_dir:
        output_dir = args.output_dir
    elif root.name == "OpenCV":
        output_dir = root / "assets" / "10_segmentacion"
    else:
        output_dir = root / "Figuras" / "4_Segmentacion_Y_Descripcion_De_Regiones"
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = make_scenes()
    results = intensity_results(scene)
    color_mask, color_scores = color_result(scene)

    gray_tiles = [panel("Entrada con gradiente de luz", scene.gray), panel("Mascara de referencia", scene.gray_reference)]
    gray_tiles.extend(panel(name, mask) for name, mask, _score in results)
    gray_tiles.append(panel("Errores adaptativo media (TP/FN/FP)", error_overlay(scene.gray, results[2][1], scene.gray_reference)))
    otsu_value, _ = cv2.threshold(scene.gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    gray_tiles.append(histogram_panel(scene.gray, otsu_value, 90))
    save_grid(gray_tiles, 3, output_dir / "1_Umbrales_Intensidad.png")

    color_tiles = [
        panel("Escena BGR (objeto rojo y distractor)", scene.color),
        panel("Referencia: solo el objeto", scene.color_reference),
        panel("Mascara HSV inRange", color_mask),
        panel("Errores del umbral de color", error_overlay(scene.color, color_mask, scene.color_reference)),
    ]
    save_grid(color_tiles, 2, output_dir / "1_Umbral_Color_HSV.png")
    write_metrics(output_dir / "1_metricas_umbralizacion.csv", results, color_scores)
    print_metrics(results, color_scores)
    print(f"Recursos guardados en: {output_dir}")


if __name__ == "__main__":
    main()
