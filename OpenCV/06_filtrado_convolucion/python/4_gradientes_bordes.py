#!/usr/bin/env python3
"""Visualiza derivadas y compara Canny ante ruido, suavizado y umbrales."""

from __future__ import annotations

import argparse
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
NOISE_ROI = (slice(25, 108), slice(270, 315))
SIGMAS = (0.0, 0.8, 1.6)
THRESHOLDS = ((30, 90), (60, 180), (100, 200))


@dataclass(frozen=True)
class Scene:
    clean: np.ndarray
    noisy: np.ndarray
    shape_mask: np.ndarray


@dataclass(frozen=True)
class EdgeMetrics:
    precision: float
    recall: float
    f1: float
    noise_edge_percent: float


def ascii_label(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char)).replace("–", "-").replace("—", "-")


def make_scene(height: int = 240, width: int = 320, noise_sigma: float = 18.0) -> Scene:
    """Formas de contraste distinto y un parche uniforme reservado al ruido."""
    clean = np.full((height, width), 42, dtype=np.uint8)
    shape_mask = np.zeros((height, width), dtype=np.uint8)

    cv2.rectangle(clean, (30, 25), (118, 104), 190, -1)
    cv2.rectangle(shape_mask, (30, 25), (118, 104), 255, -1)

    cv2.circle(clean, (211, 69), 33, 158, -1)
    cv2.circle(shape_mask, (211, 69), 33, 255, -1)

    polygon = np.asarray([[37, 145], [143, 169], [115, 215], [43, 194]], np.int32)
    cv2.fillPoly(clean, [polygon], 220)
    cv2.fillPoly(shape_mask, [polygon], 255)

    # Un escalón de menor contraste y un patrón fino comparan sensibilidad y escala.
    cv2.rectangle(clean, (177, 142), (249, 205), 91, -1)
    cv2.rectangle(shape_mask, (177, 142), (249, 205), 255, -1)
    for x in range(183, 246, 9):
        cv2.line(clean, (x, 151), (x, 195), 218, 2)
        cv2.line(shape_mask, (x, 151), (x, 195), 255, 2)

    rng = np.random.default_rng(3404)
    noise = rng.normal(0.0, noise_sigma, clean.shape)
    noisy = np.clip(np.rint(clean.astype(np.float32) + noise), 0, 255).astype(np.uint8)
    return Scene(clean=clean, noisy=noisy, shape_mask=shape_mask)


def signed_view(values: np.ndarray) -> np.ndarray:
    """Codifica derivadas negativas y positivas alrededor de gris neutro."""
    limit = float(np.percentile(np.abs(values), 99.0))
    limit = max(limit, 1.0)
    normalized = np.clip(values.astype(np.float32) / limit, -1.0, 1.0)
    return np.clip(np.rint(127.5 + 127.5 * normalized), 0, 255).astype(np.uint8)


def magnitude_view(magnitude: np.ndarray) -> np.ndarray:
    limit = max(float(np.percentile(magnitude, 99.0)), 1.0)
    return np.clip(np.rint(magnitude * (255.0 / limit)), 0, 255).astype(np.uint8)


def orientation_view(gx: np.ndarray, gy: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    angle = cv2.phase(gx, gy, angleInDegrees=True)
    hsv = np.zeros((*gx.shape, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.mod(angle / 2.0, 180).astype(np.uint8)
    hsv[:, :, 1] = np.where(magnitude > 12.0, 255, 0).astype(np.uint8)
    hsv[:, :, 2] = magnitude_view(magnitude)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def panel(title: str, image: np.ndarray, width: int = 330, height: int = 270) -> np.ndarray:
    shown = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    max_w, max_h = width - 18, height - 58
    scale = min(max_w / shown.shape[1], max_h / shown.shape[0])
    size = (max(1, int(shown.shape[1] * scale)), max(1, int(shown.shape[0] * scale)))
    resized = cv2.resize(shown, size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), (28, 35, 44), dtype=np.uint8)
    cv2.putText(canvas, ascii_label(title), (10, 25), FONT, 0.42, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - resized.shape[1]) // 2
    y = 42 + (height - 48 - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def save_grid(tiles: list[np.ndarray], columns: int, path: Path) -> None:
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(f"No se pudo guardar la figura: {path}")


def metric_pair(predicted: np.ndarray, reference: np.ndarray, tolerance_px: float = 2.0) -> tuple[float, float, float]:
    predicted_binary = np.where(predicted > 0, 255, 0).astype(np.uint8)
    reference_binary = np.where(reference > 0, 255, 0).astype(np.uint8)
    to_reference = cv2.distanceTransform(255 - reference_binary, cv2.DIST_L2, 3)
    to_predicted = cv2.distanceTransform(255 - predicted_binary, cv2.DIST_L2, 3)

    pred_count = int(cv2.countNonZero(predicted_binary))
    ref_count = int(cv2.countNonZero(reference_binary))
    if pred_count == 0 or ref_count == 0:
        return 0.0, 0.0, 0.0

    precision_hits = int(np.count_nonzero((predicted_binary > 0) & (to_reference <= tolerance_px)))
    recall_hits = int(np.count_nonzero((reference_binary > 0) & (to_predicted <= tolerance_px)))
    precision = precision_hits / pred_count
    recall = recall_hits / ref_count
    f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
    return precision, recall, f1


def canny_edges(image: np.ndarray, sigma: float, thresholds: tuple[int, int]) -> np.ndarray:
    source = image
    if sigma > 0:
        kernel = int(np.ceil(6 * sigma)) | 1
        source = cv2.GaussianBlur(image, (kernel, kernel), sigmaX=sigma, sigmaY=sigma)
    return cv2.Canny(source, thresholds[0], thresholds[1], L2gradient=True)


def measure_edges(edges: np.ndarray, reference: np.ndarray) -> EdgeMetrics:
    precision, recall, f1 = metric_pair(edges, reference)
    noise_percent = 100.0 * cv2.countNonZero(edges[NOISE_ROI]) / edges[NOISE_ROI].size
    return EdgeMetrics(precision, recall, f1, noise_percent)


def gradient_figure(scene: Scene, output_dir: Path) -> None:
    gx = cv2.Sobel(scene.noisy, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(scene.noisy, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    laplacian = cv2.Laplacian(scene.noisy, cv2.CV_32F, ksize=3)
    smoothed = cv2.GaussianBlur(scene.noisy, (5, 5), sigmaX=0.8, sigmaY=0.8)
    laplacian_smoothed = cv2.Laplacian(smoothed, cv2.CV_32F, ksize=3)
    reference = cv2.Canny(scene.shape_mask, 50, 150)
    tiles = [
        panel("Imagen limpia", scene.clean),
        panel("Entrada con ruido", scene.noisy),
        panel("Sobel Ix (gris = cero)", signed_view(gx)),
        panel("Sobel Iy (gris = cero)", signed_view(gy)),
        panel("Magnitud del gradiente", magnitude_view(magnitude)),
        panel("Direccion (color) y magnitud", orientation_view(gx, gy, magnitude)),
        panel("Laplaciana firmada (gris = cero)", signed_view(laplacian)),
        panel("Laplaciana tras suavizado", signed_view(laplacian_smoothed)),
        panel("Bordes geometricos conocidos", reference),
    ]
    save_grid(tiles, 3, output_dir / "4_Gradientes_Y_Laplaciana.png")


def canny_figure(scene: Scene, reference: np.ndarray, output_dir: Path) -> dict[tuple[float, tuple[int, int]], EdgeMetrics]:
    tiles: list[np.ndarray] = []
    results: dict[tuple[float, tuple[int, int]], EdgeMetrics] = {}
    for sigma in SIGMAS:
        for low, high in THRESHOLDS:
            edges = canny_edges(scene.noisy, sigma, (low, high))
            metrics = measure_edges(edges, reference)
            results[(sigma, (low, high))] = metrics
            title = f"sigma {sigma:g} | umbrales {low}/{high} | F1 {metrics.f1:.2f}"
            tiles.append(panel(title, edges))
    save_grid(tiles, 3, output_dir / "4_Canny_Suavizado_Y_Umbrales.png")
    return results


def print_metrics(results: dict[tuple[float, tuple[int, int]], EdgeMetrics]) -> None:
    print("sigma  umbrales  precision  recall  F1 (tol. 2 px)  bordes en parche plano %")
    for (sigma, (low, high)), metrics in results.items():
        print(
            f"{sigma:>4.1f}   {low:>3}/{high:<3}      {metrics.precision:>5.2f}     {metrics.recall:>5.2f}"
            f"       {metrics.f1:>5.2f}                  {metrics.noise_edge_percent:>6.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Carpeta donde guardar las dos figuras")
    parser.add_argument("--noise-sigma", type=float, default=18.0, help="Desviacion del ruido gaussiano sintético")
    args = parser.parse_args()
    if args.noise_sigma < 0:
        parser.error("--noise-sigma debe ser mayor o igual que cero")

    project_root = Path(__file__).resolve().parents[2]
    output_dir = args.output_dir or project_root / "Figuras" / "3_Filtrado_Mejora_Y_Bordes"
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = make_scene(noise_sigma=args.noise_sigma)
    reference = cv2.Canny(scene.shape_mask, 50, 150)

    gradient_figure(scene, output_dir)
    results = canny_figure(scene, reference, output_dir)
    print_metrics(results)
    print(f"Figuras guardadas en: {output_dir}")


if __name__ == "__main__":
    main()
