#!/usr/bin/env python3
"""Compara realces de intensidad y mide sus efectos en una escena controlada."""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
FLAT_ROI = (slice(28, 72), slice(260, 306))
COLOR_ROI = (slice(90, 145), slice(32, 96))


def ascii_label(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char)).replace("–", "-").replace("—", "-")


def make_scene(height: int = 240, width: int = 320) -> np.ndarray:
    """Genera una escena BGR con iluminación desigual, color, detalle y ruido."""
    y, x = np.indices((height, width), dtype=np.float32)
    base = np.full((height, width, 3), (105, 112, 121), dtype=np.float32)

    # Formas y texturas con niveles distintos bajo una iluminación suave variable.
    cv2.rectangle(base, (24, 28), (112, 82), (176, 184, 194), -1)
    cv2.rectangle(base, (32, 35), (70, 75), (42, 48, 56), -1)
    cv2.circle(base, (211, 64), 30, (42, 58, 210), -1)
    cv2.rectangle(base, (26, 105), (154, 211), (63, 72, 81), -1)
    for x0 in range(34, 151, 10):
        cv2.line(base, (x0, 115), (x0, 198), (210, 218, 227), 3)
    cv2.rectangle(base, (177, 115), (291, 207), (187, 193, 201), -1)
    cv2.rectangle(base, (190, 128), (236, 195), (58, 64, 73), -1)
    cv2.putText(base, "CV", (245, 177), FONT, 1.0, (47, 54, 68), 2, cv2.LINE_AA)

    illumination = 0.42 + 0.48 * (x / max(width - 1, 1))
    illumination *= 0.91 + 0.09 * np.cos((y / height) * np.pi)
    scene = base * illumination[..., None]
    rng = np.random.default_rng(3303)
    scene += rng.normal(0.0, 5.0, scene.shape).astype(np.float32)
    scene[:, 258:309] = 92.0 * illumination[:, 258:309, None] + rng.normal(
        0.0, 5.0, (height, 51, 3)
    )
    return np.clip(scene, 0, 255).astype(np.uint8)


def luminance(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]


def replace_luminance(image: np.ndarray, new_l: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = new_l
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def percentile_stretch(channel: np.ndarray) -> np.ndarray:
    low, high = np.percentile(channel, (2, 98))
    if high <= low:
        return channel.copy()
    stretched = (channel.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(np.rint(stretched), 0, 255).astype(np.uint8)


def make_results(image: np.ndarray) -> dict[str, np.ndarray]:
    l_channel = luminance(image)
    gamma_l = np.clip(np.rint(255.0 * (l_channel / 255.0) ** 0.68), 0, 255).astype(np.uint8)
    equalized_l = cv2.equalizeHist(l_channel)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_l = clahe.apply(l_channel)
    # Este método de comparación deliberadamente cambia el tratamiento de color.
    channels_equalized = cv2.merge([cv2.equalizeHist(c) for c in cv2.split(image)])
    return {
        "Original": image,
        "Estiramiento lineal P2–P98": replace_luminance(image, percentile_stretch(l_channel)),
        "Gamma (0,68)": replace_luminance(image, gamma_l),
        "Igualación global": replace_luminance(image, equalized_l),
        "CLAHE en luminancia": replace_luminance(image, clahe_l),
        "Igualación por canal BGR": channels_equalized,
    }


def metrics(image: np.ndarray) -> tuple[float, float, float]:
    l_channel = luminance(image)
    p2, p98 = np.percentile(l_channel, (2, 98))
    saturation = 100.0 * np.mean((l_channel <= 2) | (l_channel >= 253))
    noise_std = float(np.std(l_channel[FLAT_ROI]))
    return float(p98 - p2), noise_std, float(saturation)


def hue_shift_degrees(original: np.ndarray, transformed: np.ndarray) -> float:
    original_h = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)[COLOR_ROI][:, :, 0].astype(np.float32) * 2
    transformed_h = cv2.cvtColor(transformed, cv2.COLOR_BGR2HSV)[COLOR_ROI][:, :, 0].astype(np.float32) * 2
    valid = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)[COLOR_ROI][:, :, 1] > 45
    if not np.any(valid):
        return 0.0
    delta = (transformed_h[valid] - original_h[valid] + 180.0) % 360.0 - 180.0
    return float(np.mean(np.abs(delta)))


def panel(title: str, image: np.ndarray, width: int = 330, height: int = 270) -> np.ndarray:
    max_w, max_h = width - 18, height - 58
    scale = min(max_w / image.shape[1], max_h / image.shape[0])
    size = (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), (28, 35, 44), dtype=np.uint8)
    cv2.putText(canvas, ascii_label(title), (10, 25), FONT, 0.43, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - resized.shape[1]) // 2
    y = 42 + (height - 48 - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def save_grid(tiles: list[np.ndarray], columns: int, path: Path) -> None:
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(f"No se pudo guardar la figura: {path}")


def plot_lines(series: dict[str, np.ndarray], title: str, path: Path) -> None:
    width, height = 900, 560
    left, top, plot_w, plot_h = 78, 70, 760, 365
    canvas = np.full((height, width, 3), (250, 250, 250), dtype=np.uint8)
    cv2.putText(canvas, ascii_label(title), (left, 38), FONT, 0.68, (25, 30, 38), 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (left, top), (left + plot_w, top + plot_h), (40, 45, 50), 1)
    for tick in range(0, 256, 64):
        px = left + int(tick / 255 * plot_w)
        py = top + plot_h - int(tick / 255 * plot_h)
        cv2.line(canvas, (px, top), (px, top + plot_h), (222, 225, 228), 1)
        cv2.line(canvas, (left, py), (left + plot_w, py), (222, 225, 228), 1)
        cv2.putText(canvas, str(tick), (px - 10, top + plot_h + 24), FONT, 0.38, (45, 48, 52), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(tick), (left - 40, py + 4), FONT, 0.38, (45, 48, 52), 1, cv2.LINE_AA)
    colors = [(208, 106, 40), (50, 142, 60), (45, 91, 205)]
    for (name, values), color in zip(series.items(), colors):
        points = []
        for x_value, y_value in enumerate(values):
            points.append((left + round(x_value / 255 * plot_w), top + plot_h - round(float(y_value) / 255 * plot_h)))
        cv2.polylines(canvas, [np.asarray(points, np.int32)], False, color, 2, cv2.LINE_AA)
    legend_y = top + plot_h + 58
    for index, (name, _) in enumerate(series.items()):
        x0 = left + index * 245
        cv2.line(canvas, (x0, legend_y), (x0 + 26, legend_y), colors[index], 3)
        cv2.putText(canvas, ascii_label(name), (x0 + 34, legend_y + 5), FONT, 0.43, (35, 38, 42), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Intensidad de entrada", (left + 285, height - 14), FONT, 0.45, (35, 38, 42), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Salida", (12, top + 8), FONT, 0.4, (35, 38, 42), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar la figura: {path}")


def plot_histograms(results: dict[str, np.ndarray], path: Path) -> None:
    width, height = 1000, 680
    left, top, plot_w, plot_h = 82, 72, 850, 455
    canvas = np.full((height, width, 3), (250, 250, 250), dtype=np.uint8)
    cv2.putText(canvas, "Histogramas de luminosidad (normalizados por su maximo)", (left, 38), FONT, 0.58, (25, 30, 38), 1, cv2.LINE_AA)
    colors = [(85, 88, 92), (210, 112, 44), (50, 142, 60), (45, 91, 205), (170, 72, 155)]
    selected = list(results.items())[:5]
    hists = []
    for _, image in selected:
        hist = cv2.calcHist([luminance(image)], [0], None, [256], [0, 256]).ravel()
        smooth = cv2.GaussianBlur(hist.reshape(-1, 1), (1, 9), 2.0).ravel()
        hists.append(smooth / max(float(smooth.max()), 1.0))
    cv2.rectangle(canvas, (left, top), (left + plot_w, top + plot_h), (40, 45, 50), 1)
    for tick in range(0, 256, 64):
        px = left + int(tick / 255 * plot_w)
        cv2.line(canvas, (px, top), (px, top + plot_h), (225, 227, 229), 1)
    for (name, _), hist, color in zip(selected, hists, colors):
        points = [(left + round(i / 255 * plot_w), top + plot_h - round(float(v) * plot_h)) for i, v in enumerate(hist)]
        cv2.polylines(canvas, [np.asarray(points, np.int32)], False, color, 2, cv2.LINE_AA)
    for index, (name, _) in enumerate(selected):
        x0 = left + (index % 3) * 280
        y0 = top + plot_h + 38 + (index // 3) * 32
        cv2.line(canvas, (x0, y0), (x0 + 25, y0), colors[index], 3)
        cv2.putText(canvas, ascii_label(name), (x0 + 32, y0 + 5), FONT, 0.4, (35, 38, 42), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Intensidad", (left + 380, height - 13), FONT, 0.43, (35, 38, 42), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar la figura: {path}")


def print_metrics(results: dict[str, np.ndarray]) -> None:
    print("Método                          Rango P2–P98   Desv. ROI plana   Saturación %")
    for name, image in results.items():
        value_range, noise_std, saturation = metrics(image)
        print(f"{name:<31} {value_range:>8.1f}         {noise_std:>8.2f}        {saturation:>8.2f}")
    print(f"Cambio medio de matiz (ROI roja): por canal BGR = {hue_shift_degrees(results['Original'], results['Igualación por canal BGR']):.1f}°")
    print(f"Cambio medio de matiz (ROI roja): CLAHE luminancia = {hue_shift_degrees(results['Original'], results['CLAHE en luminancia']):.1f}°")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Carpeta donde guardar las figuras")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    output_dir = args.output_dir or project_root / "Figuras" / "3_Filtrado_Mejora_Y_Bordes"
    output_dir.mkdir(parents=True, exist_ok=True)

    scene = make_scene()
    results = make_results(scene)
    panels = [panel(name, image) for name, image in results.items()]
    save_grid(panels, 3, output_dir / "3_Comparativa_Realce.png")

    input_l = luminance(scene)
    low, high = np.percentile(input_l, (2, 98))
    linear_curve = np.clip((np.arange(256, dtype=np.float32) - low) * (255.0 / (high - low)), 0, 255)
    gamma_curve = 255.0 * (np.arange(256, dtype=np.float32) / 255.0) ** 0.68
    cdf = cv2.calcHist([input_l], [0], None, [256], [0, 256]).ravel().cumsum()
    cdf_curve = 255.0 * cdf / cdf[-1]
    plot_lines(
        {"Lineal P2–P98": linear_curve, "Gamma 0,68": gamma_curve, "Igualación global (CDF)": cdf_curve},
        "Curvas de transformacion puntuales y globales",
        output_dir / "3_Curvas_De_Transferencia.png",
    )
    plot_histograms(results, output_dir / "3_Histogramas_Comparados.png")
    print_metrics(results)
    flat_original = metrics(results["Original"])[1]
    flat_clahe = metrics(results["CLAHE en luminancia"])[1]
    assert flat_clahe > flat_original, "La escena no mostró amplificación del ruido en el parche plano"
    assert hue_shift_degrees(results["Original"], results["Igualación por canal BGR"]) > hue_shift_degrees(
        results["Original"], results["CLAHE en luminancia"]
    ), "La escena no mostró el cambio de matiz esperado al igualar cada canal"
    print(f"Figuras guardadas en: {output_dir}")


if __name__ == "__main__":
    main()
