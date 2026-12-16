#!/usr/bin/env python3
"""Genera ejemplos reproducibles de histogramas, ROI y tablas LUT."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


LEVELS = np.array([35, 95, 155, 215], dtype=np.uint8)


def make_scene() -> tuple[np.ndarray, np.ndarray]:
    """Construye una escena gris con un gradiente, textura y una ROI rectangular."""
    height, width = 320, 480
    horizontal = np.linspace(28, 222, width, dtype=np.float32)[None, :]
    scene = np.repeat(horizontal, height, axis=0)
    rng = np.random.default_rng(20261216)
    scene += rng.normal(0.0, 5.0, size=(height, width)).astype(np.float32)
    gray = np.clip(scene, 0, 255).astype(np.uint8)

    cv2.rectangle(gray, (286, 60), (430, 150), 242, thickness=-1)
    cv2.circle(gray, (342, 235), 48, 34, thickness=-1)
    cv2.line(gray, (20, 265), (260, 265), 125, thickness=3)

    roi_mask = np.zeros_like(gray)
    roi_mask[54:260, 35:205] = 255
    return gray, roi_mask


def normalized_histogram(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    counts = cv2.calcHist([image], [0], mask, [256], [0, 256]).reshape(-1).astype(np.float64)
    total = counts.sum()
    if total == 0:
        raise ValueError("El conjunto de píxeles del histograma está vacío.")
    return counts / total


def draw_histogram_plot(
    histograms: list[tuple[str, np.ndarray, tuple[int, int, int], bool]],
    title: str,
    width: int = 570,
    height: int = 355,
) -> np.ndarray:
    """Dibuja histogramas normalizados; la última opción controla línea discontinua."""
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 40, 50), 1, cv2.LINE_AA)
    left, top, plot_width, plot_height = 56, 48, width - 78, height - 105
    right, bottom = left + plot_width, top + plot_height
    maximum = max(float(hist.max()) for _, hist, _, _ in histograms) * 1.12
    maximum = max(maximum, 1e-12)

    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = int(round(bottom - fraction * plot_height))
        cv2.line(canvas, (left, y), (right, y), (224, 228, 232), 1)
        cv2.putText(canvas, f"{fraction * maximum * 100:.1f}%", (2, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (75, 85, 95), 1, cv2.LINE_AA)
    for intensity in (0, 64, 128, 192, 255):
        x = left + int(round(intensity * plot_width / 255))
        cv2.line(canvas, (x, top), (x, bottom), (235, 237, 239), 1)
        cv2.putText(canvas, str(intensity), (x - 11, bottom + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 80, 90), 1, cv2.LINE_AA)
    cv2.line(canvas, (left, top), (left, bottom), (55, 65, 75), 1)
    cv2.line(canvas, (left, bottom), (right, bottom), (55, 65, 75), 1)
    cv2.putText(canvas, "Intensidad", (left + plot_width // 2 - 35, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (50, 60, 70), 1, cv2.LINE_AA)

    for name, hist, color, dashed in histograms:
        points = []
        for value, fraction in enumerate(hist):
            x = left + int(round(value * plot_width / 255))
            y = bottom - int(round(float(fraction) / maximum * plot_height))
            points.append((x, y))
        if dashed:
            for index in range(0, 255, 2):
                cv2.line(canvas, points[index], points[index + 1], color, 2, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    legend_x = left + 10
    for name, _, color, _ in histograms:
        cv2.line(canvas, (legend_x, top + 8), (legend_x + 23, top + 8), color, 2, cv2.LINE_AA)
        cv2.putText(canvas, name, (legend_x + 29, top + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (45, 55, 65), 1, cv2.LINE_AA)
        legend_x += 145
    return canvas


def make_global_roi_figure(output_path: Path, source_path: Path) -> tuple[np.ndarray, np.ndarray]:
    gray, roi_mask = make_scene()
    global_hist = normalized_histogram(gray)
    roi_hist = normalized_histogram(gray, roi_mask)
    assert np.isclose(global_hist.sum(), 1.0)
    assert np.isclose(roi_hist.sum(), 1.0)
    assert int(np.count_nonzero(roi_mask)) == 170 * 206

    x0, y0, x1, y1 = 35, 54, 205, 260
    marked = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(marked, (x0, y0), (x1 - 1, y1 - 1), (20, 35, 230), 3)
    cv2.putText(marked, "ROI", (x0 + 5, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 35, 230), 2, cv2.LINE_AA)
    write_image(source_path, marked)

    resized = cv2.resize(marked, (480, 320), interpolation=cv2.INTER_AREA)
    plot = draw_histogram_plot(
        [
            ("Global", global_hist, (65, 70, 75), False),
            ("ROI", roi_hist, (35, 125, 225), False),
        ],
        "Histograma normalizado",
    )
    figure = np.full((410, 1080, 3), 250, dtype=np.uint8)
    cv2.putText(figure, "Mismo numero de bins, distintos conjuntos de pixeles", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (25, 35, 45), 1, cv2.LINE_AA)
    cv2.putText(figure, "Escena y ROI", (20, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (45, 55, 65), 1, cv2.LINE_AA)
    figure[72:392, 18:498] = resized
    figure[45:400, 505:1075] = plot
    write_image(output_path, figure)
    return global_hist, roi_hist


def make_equal_histogram_images() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = 160, 240
    # Cuatro franjas verticales con la misma cantidad de píxeles por nivel.
    bands = np.tile(np.repeat(LEVELS, width // len(LEVELS)), (height, 1))
    # Un mosaico de bloques cambia la disposición, pero conserva esas cantidades.
    rows, cols = np.indices((height, width))
    checker = LEVELS[((rows // 8) + (cols // 12)) % len(LEVELS)]

    histogram_bands = cv2.calcHist([bands], [0], None, [256], [0, 256])
    histogram_checker = cv2.calcHist([checker], [0], None, [256], [0, 256])
    assert np.array_equal(histogram_bands, histogram_checker)
    assert not np.array_equal(bands, checker)
    assert all(int(histogram_bands[level, 0]) == height * width // len(LEVELS) for level in LEVELS)
    return bands, checker, histogram_bands.reshape(-1).astype(np.float64) / (height * width)


def make_same_histogram_figure(output_path: Path) -> None:
    bands, checker, hist = make_equal_histogram_images()
    panel_width, panel_height = 280, 220
    figure = np.full((430, 1190, 3), 250, dtype=np.uint8)
    cv2.putText(figure, "El histograma ignora donde aparece cada intensidad", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (25, 35, 45), 1, cv2.LINE_AA)

    bands_panel = cv2.cvtColor(cv2.resize(bands, (panel_width, panel_height), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    checker_panel = cv2.cvtColor(cv2.resize(checker, (panel_width, panel_height), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    figure[68:288, 18 : 18 + panel_width] = bands_panel
    figure[68:288, 310 : 310 + panel_width] = checker_panel
    cv2.putText(figure, "Franjas", (18, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 45, 55), 1, cv2.LINE_AA)
    cv2.putText(figure, "Mosaico", (310, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 45, 55), 1, cv2.LINE_AA)

    plot = draw_histogram_plot(
        [
            ("Franjas", hist, (65, 70, 75), False),
            ("Mosaico", hist.copy(), (35, 125, 225), True),
        ],
        "Histogramas normalizados (curvas coincidentes)",
        width=545,
        height=330,
    )
    figure[52:382, 620:1165] = plot
    cv2.putText(figure, "Cada nivel tiene exactamente el 25 % de los pixeles en ambas imagenes.", (20, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 45, 55), 1, cv2.LINE_AA)
    write_image(output_path, figure)


def draw_lut_plot(lut: np.ndarray, width: int = 520, height: int = 320) -> np.ndarray:
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, "LUT: entrada -> salida", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 40, 50), 1, cv2.LINE_AA)
    left, top, plot_width, plot_height = 48, 42, width - 68, height - 90
    bottom = top + plot_height
    for value in (0, 64, 128, 192, 255):
        x = left + int(round(value * plot_width / 255))
        y = bottom - int(round(value * plot_height / 255))
        cv2.line(canvas, (x, top), (x, bottom), (232, 235, 238), 1)
        cv2.line(canvas, (left, y), (left + plot_width, y), (232, 235, 238), 1)
        cv2.putText(canvas, str(value), (x - 10, bottom + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (70, 80, 90), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(value), (4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (70, 80, 90), 1, cv2.LINE_AA)
    cv2.line(canvas, (left, bottom), (left + plot_width, top), (175, 180, 185), 1)
    points = [
        (left + int(round(x * plot_width / 255)), bottom - int(round(int(lut[x]) * plot_height / 255)))
        for x in range(256)
    ]
    cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, (35, 125, 225), 2, cv2.LINE_AA)
    return canvas


def make_lut_figure(output_path: Path) -> tuple[int, int, int]:
    gray, _ = make_scene()
    inputs = np.arange(256, dtype=np.float64)
    # Extiende el tramo [45, 200] a [0, 255]; los extremos quedan recortados.
    lut = np.interp(inputs, [0, 45, 200, 255], [0, 0, 255, 255]).astype(np.uint8).reshape(256, 1)
    transformed = cv2.LUT(gray, lut)
    assert np.all(np.diff(lut.reshape(-1).astype(np.int16)) >= 0)
    assert lut[0, 0] == 0 and lut[45, 0] == 0 and lut[200, 0] == 255 and lut[255, 0] == 255
    assert np.array_equal(transformed, lut.reshape(-1)[gray])

    original_hist = normalized_histogram(gray)
    transformed_hist = normalized_histogram(transformed)
    original_panel = cv2.cvtColor(cv2.resize(gray, (500, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    transformed_panel = cv2.cvtColor(cv2.resize(transformed, (500, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    lut_plot = draw_lut_plot(lut.reshape(-1))
    hist_plot = draw_histogram_plot(
        [
            ("Antes", original_hist, (65, 70, 75), False),
            ("Despues", transformed_hist, (35, 125, 225), False),
        ],
        "Distribucion antes y despues",
        width=520,
        height=320,
    )

    figure = np.full((770, 1100, 3), 250, dtype=np.uint8)
    cv2.putText(figure, "Una LUT transforma cada intensidad de forma puntual", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (25, 35, 45), 1, cv2.LINE_AA)
    cv2.putText(figure, "Original", (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 45, 55), 1, cv2.LINE_AA)
    cv2.putText(figure, "LUT de contraste", (560, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 45, 55), 1, cv2.LINE_AA)
    figure[72:372, 18:518] = original_panel
    figure[72:392, 560:1080] = lut_plot
    cv2.putText(figure, "Resultado", (18, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 45, 55), 1, cv2.LINE_AA)
    cv2.putText(figure, "El histograma cambia al redistribuir los niveles", (560, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 45, 55), 1, cv2.LINE_AA)
    figure[432:732, 18:518] = transformed_panel
    figure[420:740, 560:1080] = hist_plot
    clipped_low = int(np.count_nonzero(transformed == 0))
    clipped_high = int(np.count_nonzero(transformed == 255))
    cv2.putText(figure, f"Recortados en 0: {clipped_low} | en 255: {clipped_high}", (18, 755), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 45, 55), 1, cv2.LINE_AA)
    write_image(output_path, figure)
    return clipped_low, clipped_high, int(np.count_nonzero(transformed != gray))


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
    parser.add_argument("--output-dir", type=Path, default=default_output, help="Carpeta donde se guardan las figuras.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    global_hist, roi_hist = make_global_roi_figure(
        args.output_dir / "3_Histogramas_Global_y_ROI.png",
        args.output_dir / "3_Escena_Gris_ROI.png",
    )
    make_same_histogram_figure(args.output_dir / "3_Mismo_Histograma_Distinta_Estructura.png")
    clipped_low, clipped_high, changed = make_lut_figure(args.output_dir / "3_LUT_Contraste.png")

    print(f"Figuras guardadas en: {args.output_dir}")
    print(f"Histogramas normalizados: suma global={global_hist.sum():.3f}, suma ROI={roi_hist.sum():.3f}.")
    print("Las imagenes de franjas y mosaico tienen histogramas exactamente iguales y estructuras distintas.")
    print(f"La LUT cambio {changed} pixeles; valores recortados: {clipped_low} en 0 y {clipped_high} en 255.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
