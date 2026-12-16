#!/usr/bin/env python3
"""Ilustra conectividad y sensibilidad de watershed a las semillas."""

from __future__ import annotations

import argparse
import csv
import itertools
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
PALETTE = ((70, 170, 235), (70, 205, 95), (220, 115, 80), (185, 90, 205), (50, 205, 210))


@dataclass(frozen=True)
class Scene:
    image: np.ndarray
    binary: np.ndarray
    reference: np.ndarray
    centers: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class Segmentation:
    name: str
    labels: np.ndarray
    regions: int
    mean_best_iou: float


def make_scene(height: int = 280, width: int = 420) -> Scene:
    """Escena reproducible de dos discos oscuros, similares y solapados."""
    centers = ((164, 140), (236, 140))
    radius = 52
    y = np.linspace(184, 207, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 8, width, dtype=np.float32)[None, :]
    gray = np.broadcast_to(y, (height, width)).copy() + 1.5 * np.sin(x)
    first = np.zeros((height, width), dtype=np.uint8)
    second = np.zeros_like(first)
    cv2.circle(first, centers[0], radius, 255, -1, cv2.LINE_AA)
    cv2.circle(second, centers[1], radius, 255, -1, cv2.LINE_AA)

    reference = np.zeros((height, width), dtype=np.int32)
    only_first = (first > 0) & (second == 0)
    only_second = (second > 0) & (first == 0)
    both = (first > 0) & (second > 0)
    reference[only_first] = 2
    reference[only_second] = 3
    yy, xx = np.indices((height, width))
    distance_first = (xx - centers[0][0]) ** 2 + (yy - centers[0][1]) ** 2
    distance_second = (xx - centers[1][0]) ** 2 + (yy - centers[1][1]) ** 2
    reference[both & (distance_first <= distance_second)] = 2
    reference[both & (distance_first > distance_second)] = 3

    gray[reference == 2] = 119
    gray[reference == 3] = 126
    # Una frontera tenue dentro del solapamiento: difícil de separar por umbral.
    cv2.line(gray, (200, 104), (200, 176), 130, 1, cv2.LINE_AA)
    yy_texture, xx_texture = np.indices(gray.shape, dtype=np.float32)
    gray += 0.32 * np.sin(0.17 * xx_texture + 0.13 * yy_texture)
    gray += 0.24 * np.cos(0.11 * xx_texture - 0.19 * yy_texture)
    gray = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY_INV)
    return Scene(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), binary, reference, centers)


def mean_best_iou(predicted: np.ndarray, reference: np.ndarray) -> tuple[int, float]:
    pred_ids = [int(value) for value in np.unique(predicted) if value > 1]
    ref_ids = [int(value) for value in np.unique(reference) if value > 1]
    if not ref_ids:
        return len(pred_ids), 0.0
    matrix = np.zeros((len(ref_ids), len(pred_ids)), dtype=np.float64)
    for ri, ref_id in enumerate(ref_ids):
        ref_mask = reference == ref_id
        for pi, pred_id in enumerate(pred_ids):
            pred_mask = predicted == pred_id
            intersection = np.count_nonzero(ref_mask & pred_mask)
            union = np.count_nonzero(ref_mask | pred_mask)
            matrix[ri, pi] = intersection / union if union else 0.0

    best = 0.0
    if len(pred_ids) >= len(ref_ids):
        for assignment in itertools.permutations(range(len(pred_ids)), len(ref_ids)):
            best = max(best, sum(matrix[ri, pi] for ri, pi in enumerate(assignment)))
    else:
        for ref_assignment in itertools.permutations(range(len(ref_ids)), len(pred_ids)):
            best = max(best, sum(matrix[ri, pi] for pi, ri in enumerate(ref_assignment)))
    return len(pred_ids), best / len(ref_ids)


def watershed_markers(scene: Scene, mode: str) -> np.ndarray:
    sure_background = cv2.dilate(scene.binary, np.ones((7, 7), np.uint8), iterations=1)
    markers = np.zeros(scene.binary.shape, dtype=np.int32)
    markers[sure_background == 0] = 1
    left, right = scene.centers
    if mode == "correcto":
        cv2.circle(markers, left, 14, 2, -1)
        cv2.circle(markers, right, 14, 3, -1)
    elif mode == "fusionado":
        cv2.circle(markers, left, 14, 2, -1)
    elif mode == "sobresegmentado":
        for label, (cx, cy) in enumerate((
            (left[0] - 16, left[1]), (left[0] + 16, left[1]),
            (right[0] - 16, right[1]), (right[0] + 16, right[1]),
        ), start=2):
            cv2.circle(markers, (cx, cy), 8, label, -1)
    else:
        raise ValueError(f"Modo de marcadores desconocido: {mode}")
    return markers


def run_segmentations(scene: Scene) -> tuple[list[Segmentation], np.ndarray]:
    count, connected = cv2.connectedComponents(scene.binary, connectivity=8)
    connected_labels = connected.astype(np.int32) + 1
    cases = [Segmentation("Umbral + componentes", connected_labels, count - 1,
                          mean_best_iou(connected_labels, scene.reference)[1])]
    marker_images = None
    for mode, title in (("correcto", "Watershed: 2 semillas"),
                         ("fusionado", "Watershed: 1 semilla"),
                         ("sobresegmentado", "Watershed: 4 semillas")):
        markers = watershed_markers(scene, mode)
        if mode == "correcto":
            marker_images = markers.copy()
        cv2.watershed(scene.image, markers)
        regions, score = mean_best_iou(markers, scene.reference)
        cases.append(Segmentation(title, markers, regions, score))
    assert marker_images is not None
    return cases, marker_images


def label_color(labels: np.ndarray) -> np.ndarray:
    shown = np.zeros((*labels.shape, 3), dtype=np.uint8)
    shown[labels == 1] = (42, 48, 54)
    shown[labels == 0] = (105, 105, 105)
    shown[labels == -1] = (250, 245, 235)
    for index, value in enumerate(sorted(int(v) for v in np.unique(labels) if v > 1)):
        shown[labels == value] = PALETTE[index % len(PALETTE)]
    return shown


def overlay_labels(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    color = label_color(labels)
    output = image.copy()
    region_pixels = labels > 1
    output[region_pixels] = cv2.addWeighted(image[region_pixels], 0.42, color[region_pixels], 0.58, 0)
    output[labels == -1] = (0, 220, 255)
    return output


def reference_color(reference: np.ndarray) -> np.ndarray:
    output = np.zeros((*reference.shape, 3), dtype=np.uint8)
    output[reference == 2] = PALETTE[0]
    output[reference == 3] = PALETTE[1]
    return output


def panel(title: str, image: np.ndarray, width: int = 330, height: int = 265) -> np.ndarray:
    shown = image.copy()
    if shown.ndim == 2:
        shown = cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
    scale = min((width - 18) / shown.shape[1], (height - 56) / shown.shape[0])
    size = (max(1, int(shown.shape[1] * scale)), max(1, int(shown.shape[0] * scale)))
    shown = cv2.resize(shown, size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), (29, 36, 45), dtype=np.uint8)
    plain_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    cv2.putText(canvas, plain_title, (9, 23), FONT, 0.43, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - shown.shape[1]) // 2
    y = 37 + (height - 43 - shown.shape[0]) // 2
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


def draw_grid(canvas: np.ndarray, x: int, y: int, cell: int, cells: list[tuple[int, int, tuple[int, int, int]]]) -> None:
    for row, col, color in cells:
        cv2.rectangle(canvas, (x + col * cell, y + row * cell),
                      (x + (col + 1) * cell - 2, y + (row + 1) * cell - 2), color, -1)
    for row in range(7):
        cv2.line(canvas, (x, y + row * cell), (x + 7 * cell, y + row * cell), (78, 88, 98), 1)
    for col in range(8):
        cv2.line(canvas, (x + col * cell, y), (x + col * cell, y + 6 * cell), (78, 88, 98), 1)


def concept_figure(path: Path) -> None:
    canvas = np.full((560, 980, 3), (245, 247, 249), dtype=np.uint8)
    cards = ((18, 18), (500, 18), (18, 286), (500, 286))
    titles = ("Crecimiento desde semilla", "Watershed con marcadores",
              "K-means por color", "Superpixeles")
    for (x, y), title in zip(cards, titles):
        cv2.rectangle(canvas, (x, y), (x + 460, y + 250), (225, 231, 236), -1)
        cv2.putText(canvas, title, (x + 16, y + 28), FONT, 0.62, (35, 44, 54), 1, cv2.LINE_AA)

    # Seed growth: a seed expands through connected similar pixels until a boundary.
    x, y = cards[0]
    draw_grid(canvas, x + 24, y + 58, 24,
              [(r, c, (100, 175, 205)) for r in range(1, 5) for c in range(1, 4)] +
              [(2, 4, (100, 175, 205)), (3, 4, (100, 175, 205)), (2, 2, (50, 210, 230))])
    cv2.putText(canvas, "Similitud + conectividad", (x + 218, y + 98), FONT, 0.43, (45, 54, 64), 1, cv2.LINE_AA)
    cv2.putText(canvas, "pueden causar leakage.", (x + 218, y + 121), FONT, 0.43, (45, 54, 64), 1, cv2.LINE_AA)

    # Watershed: touching regions get distinct seeds and a dividing boundary.
    x, y = cards[1]
    cv2.circle(canvas, (x + 160, y + 145), 58, (177, 190, 202), -1)
    cv2.circle(canvas, (x + 235, y + 145), 58, (177, 190, 202), -1)
    cv2.circle(canvas, (x + 145, y + 145), 17, PALETTE[0], -1)
    cv2.circle(canvas, (x + 250, y + 145), 17, PALETTE[1], -1)
    cv2.line(canvas, (x + 198, y + 89), (x + 198, y + 202), (20, 25, 30), 3)
    cv2.putText(canvas, "Las semillas controlan", (x + 292, y + 124), FONT, 0.43, (45, 54, 64), 1, cv2.LINE_AA)
    cv2.putText(canvas, "la separacion resultante.", (x + 292, y + 147), FONT, 0.43, (45, 54, 64), 1, cv2.LINE_AA)

    # Color K-means: distant cells with the same color have the same cluster label.
    x, y = cards[2]
    draw_grid(canvas, x + 24, y + 58, 24,
              [(1, 1, PALETTE[0]), (1, 2, PALETTE[0]), (2, 1, PALETTE[0]), (5, 5, PALETTE[0]),
               (5, 6, PALETTE[0]), (4, 6, PALETTE[0]), (1, 5, PALETTE[1]), (2, 5, PALETTE[1])])
    cv2.putText(canvas, "Mismo color, misma etiqueta;", (x + 218, y + 98), FONT, 0.43, (45, 54, 64), 1, cv2.LINE_AA)
    cv2.putText(canvas, "puede estar desconectada.", (x + 218, y + 121), FONT, 0.43, (45, 54, 64), 1, cv2.LINE_AA)

    # Superpixels: local, compact patches respect a coarse image boundary.
    x, y = cards[3]
    for row in range(4):
        for col in range(5):
            px, py = x + 26 + col * 38, y + 66 + row * 38
            color = (150, 178, 200) if col + row < 5 else (202, 177, 137)
            cv2.rectangle(canvas, (px, py), (px + 34, py + 34), color, -1)
            cv2.rectangle(canvas, (px, py), (px + 34, py + 34), (242, 245, 248), 1)
    cv2.putText(canvas, "Parches locales siguen", (x + 218, y + 98), FONT, 0.43, (45, 54, 64), 1, cv2.LINE_AA)
    cv2.putText(canvas, "bordes; no son objetos.", (x + 218, y + 121), FONT, 0.43, (45, 54, 64), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar la figura: {path}")


def write_metrics(path: Path, segmentations: list[Segmentation]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("metodo", "regiones_predichas", "media_iou_mejor_asignacion"))
        for item in segmentations:
            writer.writerow((item.name, item.regions, item.mean_best_iou))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Carpeta donde guardar las figuras y el CSV")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.output_dir:
        output_dir = args.output_dir
    elif root.name == "OpenCV":
        output_dir = root / "assets" / "10_segmentacion"
    else:
        output_dir = root / "Figuras" / "4_Segmentacion_Y_Descripcion_De_Regiones"
    output_dir.mkdir(parents=True, exist_ok=True)

    scene = make_scene()
    segmentations, markers = run_segmentations(scene)
    _, connected_labels = cv2.connectedComponents(scene.binary, connectivity=8)
    concept_figure(output_dir / "2_Conceptos_De_Segmentacion_Regional.png")
    tiles = [
        panel("Entrada: objetos similares que se tocan", scene.image),
        panel("Referencia: dos regiones", reference_color(scene.reference)),
        panel("Umbral global: mascara conectada", scene.binary),
        panel("Componentes: una sola etiqueta", label_color(connected_labels.astype(np.int32) + 1)),
        panel("Marcadores: fondo y dos semillas", label_color(markers)),
    ]
    for result in segmentations[1:]:
        tiles.append(panel(f"{result.name}; IoU={result.mean_best_iou:.2f}", overlay_labels(scene.image, result.labels)))
    save_grid(tiles, 3, output_dir / "2_Watershed_Y_Semillas.png")
    write_metrics(output_dir / "2_metricas_watershed.csv", segmentations)
    print("Metodo                            regiones   media IoU por objeto")
    for result in segmentations:
        print(f"{result.name:<34} {result.regions:>5}          {result.mean_best_iou:.3f}")
    print(f"Figuras y metricas guardadas en: {output_dir}")


if __name__ == "__main__":
    main()
