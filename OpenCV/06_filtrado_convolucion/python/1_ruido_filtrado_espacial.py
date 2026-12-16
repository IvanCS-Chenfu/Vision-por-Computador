#!/usr/bin/env python3
"""Compara filtros espaciales con ruido sintético y una referencia conocida."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
DETAIL_ROI = (slice(150, 225), slice(30, 150))


def make_scene(height: int = 256, width: int = 320) -> np.ndarray:
    """Escena gris con gradiente, bordes y una región de barras finas."""
    y, x = np.indices((height, width), dtype=np.float32)
    scene = np.clip(78 + 0.13 * x + 0.08 * y + 7 * np.sin(x / 47), 0, 255).astype(np.uint8)
    cv2.rectangle(scene, (28, 26), (134, 116), 190, 3)
    cv2.rectangle(scene, (50, 49), (108, 91), 54, -1)
    cv2.circle(scene, (235, 72), 38, 218, 3)
    cv2.line(scene, (183, 119), (286, 119), 38, 5)

    cv2.rectangle(scene, (30, 149), (150, 226), 61, -1)
    for x0 in range(38, 146, 8):
        cv2.rectangle(scene, (x0, 158), (x0 + 3, 216), 218, -1)
    cv2.rectangle(scene, (190, 151), (288, 224), 204, -1)
    cv2.rectangle(scene, (190, 151), (226, 224), 48, -1)
    cv2.line(scene, (237, 167), (276, 167), 93, 3)
    cv2.line(scene, (237, 185), (276, 185), 93, 3)
    cv2.line(scene, (237, 203), (276, 203), 93, 3)
    return scene


def add_gaussian(image: np.ndarray, rng: np.random.Generator, sigma: float = 18.0) -> np.ndarray:
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_impulse(image: np.ndarray, rng: np.random.Generator, density: float = 0.035) -> np.ndarray:
    noisy = image.copy()
    draw = rng.random(image.shape)
    noisy[draw < density / 2] = 0
    noisy[(draw >= density / 2) & (draw < density)] = 255
    return noisy


def filter_images(image: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "Media 5x5": cv2.blur(image, (5, 5)),
        "Gaussiano 5x5": cv2.GaussianBlur(image, (5, 5), 1.1),
        "Mediana 5x5": cv2.medianBlur(image, 5),
        "Bilateral": cv2.bilateralFilter(image, 7, 30, 7),
    }


def rmse(reference: np.ndarray, image: np.ndarray, roi: tuple[slice, slice] | None = None) -> float:
    if roi is not None:
        reference = reference[roi]
        image = image[roi]
    difference = reference.astype(np.float32) - image.astype(np.float32)
    return float(np.sqrt(np.mean(difference * difference)))


def panel(title: str, image: np.ndarray, width: int = 350, height: int = 265) -> np.ndarray:
    shown = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    max_w, max_h = width - 18, height - 58
    scale = min(max_w / shown.shape[1], max_h / shown.shape[0])
    size = (max(1, int(shown.shape[1] * scale)), max(1, int(shown.shape[0] * scale)))
    resized = cv2.resize(shown, size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), (28, 35, 44), dtype=np.uint8)
    title_size = cv2.getTextSize(title, FONT, 0.43, 1)[0]
    cv2.putText(canvas, title, (max(8, (width - title_size[0]) // 2), 25), FONT, 0.43, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - resized.shape[1]) // 2
    y = 42 + (height - 48 - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def save_grid(tiles: list[np.ndarray], columns: int, path: Path) -> None:
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    figure = np.vstack(rows)
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"No se pudo guardar la figura: {path}")


def comparison_figure(
    reference: np.ndarray,
    corrupted: np.ndarray,
    filters: dict[str, np.ndarray],
    output_dir: Path,
    prefix: str,
    noise_label: str,
) -> dict[str, tuple[float, float]]:
    outputs = {"Entrada": corrupted, **filters}
    tiles = [panel("Referencia limpia", reference), panel(noise_label, corrupted)]
    metrics: dict[str, tuple[float, float]] = {}
    for name, result in outputs.items():
        metrics[name] = (rmse(reference, result), rmse(reference, result, DETAIL_ROI))
    for name, result in filters.items():
        full_rmse, detail_rmse = metrics[name]
        tiles.append(panel(f"{name} | RMSE {full_rmse:.1f} | detalle {detail_rmse:.1f}", result))
    filename = f"1_Comparativa_{prefix}.png"
    save_grid(tiles, 3, output_dir / filename)
    return metrics


def print_metrics(title: str, metrics: dict[str, tuple[float, float]]) -> None:
    print(title)
    print("  método             RMSE global    RMSE detalle")
    for name, (full_rmse, detail_rmse) in metrics.items():
        print(f"  {name:<18} {full_rmse:>8.2f}       {detail_rmse:>8.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Carpeta donde guardar las tres figuras")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    output_dir = args.output_dir or project_root / "Figuras" / "3_Filtrado_Mejora_Y_Bordes"
    output_dir.mkdir(parents=True, exist_ok=True)

    clean = make_scene()
    rng = np.random.default_rng(3101)
    gaussian_noisy = add_gaussian(clean, rng)
    impulse_noisy = add_impulse(clean, rng)
    gaussian_frames = [add_gaussian(clean, rng) for _ in range(5)]
    temporal_average = np.rint(np.mean(np.stack(gaussian_frames).astype(np.float32), axis=0)).astype(np.uint8)
    single_rmse = rmse(clean, gaussian_frames[0])
    average_rmse = rmse(clean, temporal_average)
    assert average_rmse < single_rmse, "El promedio de capturas independientes no redujo el error"

    noise_tiles = [
        panel("Escena limpia", clean),
        panel(f"Ruido gaussiano | RMSE {rmse(clean, gaussian_noisy):.1f}", gaussian_noisy),
        panel(f"Impulsivo | RMSE {rmse(clean, impulse_noisy):.1f}", impulse_noisy),
        panel(f"Una captura | RMSE {single_rmse:.1f}", gaussian_frames[0]),
        panel(f"Media de 5 | RMSE {average_rmse:.1f}", temporal_average),
        panel("ROI de barras finas", clean[DETAIL_ROI]),
    ]
    save_grid(noise_tiles, 3, output_dir / "1_Modelos_De_Ruido_Y_Promediado.png")

    gaussian_metrics = comparison_figure(
        clean, gaussian_noisy, filter_images(gaussian_noisy), output_dir, "Ruido_Gaussiano", "Ruido gaussiano"
    )
    impulse_metrics = comparison_figure(
        clean, impulse_noisy, filter_images(impulse_noisy), output_dir, "Ruido_Impulsivo", "Ruido impulsivo"
    )

    assert gaussian_metrics["Gaussiano 5x5"][0] < gaussian_metrics["Entrada"][0], "El filtro gaussiano no redujo el RMSE gaussiano"
    assert impulse_metrics["Mediana 5x5"][0] < impulse_metrics["Media 5x5"][0], "La mediana no superó a la media para este ruido impulsivo"
    print(f"Figuras guardadas en: {output_dir}")
    print(f"RMSE promedio de cinco capturas: {single_rmse:.2f} -> {average_rmse:.2f}")
    print_metrics("Ruido gaussiano", gaussian_metrics)
    print_metrics("Ruido impulsivo", impulse_metrics)


if __name__ == "__main__":
    main()
