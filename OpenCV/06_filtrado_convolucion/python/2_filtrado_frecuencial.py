#!/usr/bin/env python3
"""Compara máscaras DFT, filtrado gaussiano espacial y tratamiento de bordes."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX


def make_scene(height: int = 256, width: int = 320) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.float32)
    image = np.clip(78 + 0.13 * x + 0.08 * y + 7 * np.sin(x / 47), 0, 255).astype(np.uint8)
    cv2.rectangle(image, (28, 26), (134, 116), 190, 3)
    cv2.rectangle(image, (50, 49), (108, 91), 54, -1)
    cv2.circle(image, (235, 72), 38, 218, 3)
    cv2.line(image, (183, 119), (286, 119), 38, 5)
    cv2.rectangle(image, (30, 149), (150, 226), 61, -1)
    for x0 in range(38, 146, 8):
        cv2.rectangle(image, (x0, 158), (x0 + 3, 216), 218, -1)
    cv2.rectangle(image, (190, 151), (288, 224), 204, -1)
    cv2.rectangle(image, (190, 151), (226, 224), 48, -1)
    return image


def frequency_radius(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    fy = np.fft.fftfreq(height).astype(np.float32)[:, None]
    fx = np.fft.fftfreq(width).astype(np.float32)[None, :]
    return np.sqrt(fx * fx + fy * fy)


def make_masks(shape: tuple[int, int], sigma: float = 2.2, cutoff: float = 0.11) -> dict[str, np.ndarray]:
    radius = frequency_radius(shape)
    ideal_low = (radius <= cutoff).astype(np.float32)
    gaussian_low = np.exp(-2.0 * np.pi**2 * sigma**2 * radius**2).astype(np.float32)
    gaussian_high = 1.0 - gaussian_low
    band_reject = ((radius < 0.115) | (radius > 0.155)).astype(np.float32)
    return {
        "Paso bajo ideal": ideal_low,
        "Paso bajo gaussiano": gaussian_low,
        "Paso alto gaussiano": gaussian_high,
        "Rechazo de banda ideal": band_reject,
    }


def dft_filter(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    spectrum = cv2.dft(image.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    filtered_spectrum = spectrum * mask[..., None]
    return cv2.idft(
        filtered_spectrum,
        flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT,
    )


def gaussian_dft(image: np.ndarray, sigma: float) -> np.ndarray:
    mask = np.exp(-2.0 * np.pi**2 * sigma**2 * frequency_radius(image.shape) ** 2).astype(np.float32)
    return dft_filter(image, mask)


def gaussian_dft_reflect_padded(image: np.ndarray, sigma: float, padding: int = 64) -> np.ndarray:
    padded = cv2.copyMakeBorder(image, padding, padding, padding, padding, cv2.BORDER_REFLECT_101)
    filtered = gaussian_dft(padded, sigma)
    return filtered[padding : padding + image.shape[0], padding : padding + image.shape[1]]


def rmse(first: np.ndarray, second: np.ndarray, margin: int = 0) -> float:
    if margin:
        first = first[margin:-margin, margin:-margin]
        second = second[margin:-margin, margin:-margin]
    difference = first.astype(np.float32) - second.astype(np.float32)
    return float(np.sqrt(np.mean(difference * difference)))


def panel(title: str, image: np.ndarray, width: int = 350, height: int = 265) -> np.ndarray:
    shown = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    max_w, max_h = width - 18, height - 58
    scale = min(max_w / shown.shape[1], max_h / shown.shape[0])
    size = (max(1, int(shown.shape[1] * scale)), max(1, int(shown.shape[0] * scale)))
    resized = cv2.resize(shown, size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), (28, 35, 44), dtype=np.uint8)
    title_size = cv2.getTextSize(title, FONT, 0.43, 1)[0]
    cv2.putText(canvas, title, (max(7, (width - title_size[0]) // 2), 25), FONT, 0.43, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - resized.shape[1]) // 2
    y = 42 + (height - 48 - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def save_grid(tiles: list[np.ndarray], columns: int, path: Path) -> None:
    figure = np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"No se pudo guardar la figura: {path}")


def masks_figure(shape: tuple[int, int], output_dir: Path) -> None:
    masks = make_masks(shape)
    tiles = [
        panel(name, (np.fft.fftshift(mask) * 255).astype(np.uint8), 350, 245)
        for name, mask in masks.items()
    ]
    save_grid(tiles, 2, output_dir / "2_Mascaras_Frecuenciales.png")


def profile_figure(
    source: np.ndarray,
    outputs: list[tuple[str, np.ndarray, tuple[int, int, int]]],
    overshoot: float,
    output_dir: Path,
) -> None:
    canvas = np.full((440, 780, 3), (28, 35, 44), dtype=np.uint8)
    cv2.putText(canvas, "Perfil a traves de una arista: corte abrupto frente a suave", (35, 32), FONT, 0.58, (240, 244, 247), 1, cv2.LINE_AA)
    x0, y0, plot_w, plot_h = 70, 65, 660, 285
    cv2.rectangle(canvas, (x0, y0), (x0 + plot_w, y0 + plot_h), (95, 105, 115), 1)
    for value in (0, 64, 128, 192, 255):
        py = y0 + plot_h - int(value / 255 * plot_h)
        cv2.line(canvas, (x0, py), (x0 + plot_w, py), (57, 65, 74), 1)
    row = source.shape[0] // 2
    labels = [("Entrada", source, (225, 225, 225)), *outputs]
    for label, image, color in labels:
        profile = image[row].astype(np.float32)
        points = []
        for index, value in enumerate(profile):
            px = x0 + int(index / (len(profile) - 1) * plot_w)
            py = y0 + plot_h - int(np.clip(value, 0, 255) / 255 * plot_h)
            points.append((px, py))
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
    for index, (label, _, color) in enumerate(labels):
        legend_x = x0 + (index % 2) * 315
        legend_y = y0 + plot_h + 28 + (index // 2) * 25
        cv2.line(canvas, (legend_x, legend_y - 5), (legend_x + 24, legend_y - 5), color, 3)
        cv2.putText(canvas, label, (legend_x + 31, legend_y), FONT, 0.45, (222, 229, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Sobreoscilacion del paso bajo ideal: {overshoot:.2f} niveles", (70, 425), FONT, 0.46, (210, 218, 226), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output_dir / "2_Ringing_Y_Perfiles.png"), canvas):
        raise OSError("No se pudo guardar la figura de perfiles")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Carpeta donde guardar las cuatro figuras")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    output_dir = args.output_dir or project_root / "Figuras" / "3_Filtrado_Mejora_Y_Bordes"
    output_dir.mkdir(parents=True, exist_ok=True)

    clean = make_scene()
    masks = make_masks(clean.shape)
    masks_figure(clean.shape, output_dir)

    ideal_low = dft_filter(clean, masks["Paso bajo ideal"])
    gaussian_low = dft_filter(clean, masks["Paso bajo gaussiano"])
    spatial_gaussian = cv2.GaussianBlur(clean, (0, 0), 2.2, borderType=cv2.BORDER_REFLECT_101)
    interior_error = rmse(gaussian_low, spatial_gaussian, margin=12)
    assert interior_error < 1.5, f"La respuesta frecuencial y espacial difieren demasiado en el interior: {interior_error:.3f}"

    ideal_clip = np.clip(ideal_low, 0, 255).astype(np.uint8)
    gaussian_clip = np.clip(gaussian_low, 0, 255).astype(np.uint8)
    spatial_clip = np.clip(spatial_gaussian, 0, 255).astype(np.uint8)
    difference = np.clip(cv2.absdiff(gaussian_clip, spatial_clip).astype(np.float32) * 8, 0, 255).astype(np.uint8)
    save_grid(
        [
            panel("Escena de entrada", clean),
            panel("Paso bajo ideal", ideal_clip),
            panel(f"Paso bajo gaussiano | error int. {interior_error:.2f}", gaussian_clip),
            panel("Gaussiano espacial", spatial_clip),
            panel("Diferencia abs. x8", difference),
            panel("Detalle y bordes", clean[140:230, 20:300]),
        ],
        3,
        output_dir / "2_Comparativa_Frecuencial_Y_Espacial.png",
    )

    edge = np.full((256, 256), 52, dtype=np.uint8)
    edge[:, edge.shape[1] // 2 :] = 190
    ideal_edge = dft_filter(edge, make_masks(edge.shape)["Paso bajo ideal"])
    gaussian_edge = dft_filter(edge, make_masks(edge.shape)["Paso bajo gaussiano"])
    spatial_edge = cv2.GaussianBlur(edge, (0, 0), 2.2, borderType=cv2.BORDER_REFLECT_101)
    center = edge.shape[1] // 2
    ideal_profile = ideal_edge[edge.shape[0] // 2]
    overshoot = max(
        float(52 - ideal_profile[center - 40 : center].min()),
        float(ideal_profile[center : center + 40].max() - 190),
        0.0,
    )
    profile_figure(
        edge,
        [
            ("Paso bajo ideal", ideal_edge, (40, 130, 255)),
            ("Paso bajo gaussiano (DFT)", gaussian_edge, (90, 215, 120)),
            ("Gaussiano espacial", spatial_edge, (255, 170, 45)),
        ],
        overshoot,
        output_dir,
    )

    boundary = np.full((192, 256), 34, dtype=np.uint8)
    cv2.rectangle(boundary, (0, 58), (19, 132), 218, -1)
    unpadded = gaussian_dft(boundary, 2.2)
    padded = gaussian_dft_reflect_padded(boundary, 2.2, padding=64)
    spatial_boundary = cv2.GaussianBlur(boundary, (0, 0), 2.2, borderType=cv2.BORDER_REFLECT_101)
    opposite_wrap = float(np.mean(unpadded[:, -8:]) - np.mean(padded[:, -8:]))
    padded_spatial_error = rmse(padded, spatial_boundary, margin=10)
    assert opposite_wrap > 0.05, f"No se detecto el wrap-around esperado en el borde opuesto: {opposite_wrap:.3f}"
    assert padded_spatial_error < 1.5, f"El padding reflejado y el filtro espacial difieren demasiado: {padded_spatial_error:.3f}"
    save_grid(
        [
            panel("Objeto pegado al borde", boundary),
            panel("DFT sin padding: borde circular", np.clip(unpadded, 0, 255).astype(np.uint8)),
            panel("DFT con padding reflejado", np.clip(padded, 0, 255).astype(np.uint8)),
            panel("Gaussiano espacial reflejado", spatial_boundary),
        ],
        2,
        output_dir / "2_Efecto_Del_Padding.png",
    )

    print(f"Figuras guardadas en: {output_dir}")
    print(f"RMSE interior entre paso bajo gaussiano DFT y espacial: {interior_error:.3f}")
    print(f"Sobreoscilacion del corte ideal: {overshoot:.2f} niveles")
    print(f"Fuga media en el borde opuesto sin/con padding: {np.mean(unpadded[:, -8:]):.3f}/{np.mean(padded[:, -8:]):.3f}; diferencia={opposite_wrap:.3f}")
    print(f"RMSE interior de padding reflejado frente a filtro espacial: {padded_spatial_error:.3f}")


if __name__ == "__main__":
    main()
