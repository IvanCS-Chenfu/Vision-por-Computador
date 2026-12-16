#!/usr/bin/env python3
"""Visualiza espectros 2D y elimina ruido periódico con una máscara notch."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX


def dft_shifted(image: np.ndarray) -> np.ndarray:
    spectrum = cv2.dft(image.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    return np.fft.fftshift(spectrum, axes=(0, 1))


def idft_shifted(spectrum: np.ndarray) -> np.ndarray:
    unshifted = np.fft.ifftshift(spectrum, axes=(0, 1))
    return cv2.idft(unshifted, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)


def log_magnitude(spectrum: np.ndarray) -> np.ndarray:
    real, imaginary = cv2.split(spectrum)
    magnitude = cv2.magnitude(real, imaginary)
    return np.log1p(magnitude)


def phase_hsv(spectrum: np.ndarray) -> np.ndarray:
    real, imaginary = cv2.split(spectrum)
    phase = cv2.phase(real, imaginary, angleInDegrees=False)
    hsv = np.zeros((*phase.shape, 3), dtype=np.uint8)
    hsv[..., 0] = np.mod(phase * (180.0 / (2 * np.pi)), 180).astype(np.uint8)
    hsv[..., 1] = 220
    hsv[..., 2] = 235
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def normalize_gray(image: np.ndarray) -> np.ndarray:
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def color_spectrum(image: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(normalize_gray(image), cv2.COLORMAP_TURBO)


def panel(title: str, image: np.ndarray, width: int = 400, height: int = 290) -> np.ndarray:
    shown = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    scale = min((width - 24) / shown.shape[1], (height - 62) / shown.shape[0])
    resized = cv2.resize(
        shown,
        (max(1, int(shown.shape[1] * scale)), max(1, int(shown.shape[0] * scale))),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas = np.full((height, width, 3), (28, 35, 44), dtype=np.uint8)
    title_size = cv2.getTextSize(title, FONT, 0.58, 1)[0]
    cv2.putText(canvas, title, ((width - title_size[0]) // 2, 30), FONT, 0.58, (240, 244, 247), 1, cv2.LINE_AA)
    x = (width - resized.shape[1]) // 2
    y = 48 + (height - 54 - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def make_grating(height: int, width: int, fx: int, fy: int, phase: float = 0.0) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.float32)
    signal = np.cos(2 * np.pi * (fx * x / width + fy * y / height) + phase)
    return (127.5 + 105 * signal).astype(np.uint8)


def patterns_figure(output_dir: Path) -> None:
    patterns = [
        ("Baja frecuencia, vertical", make_grating(192, 256, 4, 0), 4, 0),
        ("Alta frecuencia, vertical", make_grating(192, 256, 20, 0), 20, 0),
        ("Baja frecuencia, oblicua", make_grating(192, 256, 4, 6), 4, 6),
        ("Alta frecuencia, oblicua", make_grating(192, 256, 20, 15), 20, 15),
    ]
    columns = []
    for label, image, fx, fy in patterns:
        spectrum = dft_shifted(image)
        magnitude = color_spectrum(log_magnitude(spectrum))
        cy, cx = magnitude.shape[0] // 2, magnitude.shape[1] // 2
        for peak in ((cx + fx, cy + fy), (cx - fx, cy - fy)):
            cv2.circle(magnitude, peak, 3, (245, 245, 245), 1, cv2.LINE_AA)
        image_panel = panel(label, image, 380, 250)
        spectrum_panel = panel(f"Picos simetricos +/-({fx},{fy})", magnitude, 380, 250)
        columns.append(np.vstack((image_panel, spectrum_panel)))
    figure = np.hstack(columns)
    path = output_dir / "5_Patrones_y_espectros.png"
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"No se pudo guardar {path}")


def make_scene(height: int = 256, width: int = 320) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.float32)
    smooth = 92 + 0.11 * x + 0.07 * y + 10 * np.sin(x / 46) * np.cos(y / 53)
    scene = np.clip(smooth, 0, 255).astype(np.uint8)
    cv2.rectangle(scene, (34, 36), (132, 212), 184, 3)
    cv2.rectangle(scene, (61, 69), (105, 156), 64, -1)
    cv2.circle(scene, (234, 98), 39, 219, 3)
    cv2.line(scene, (181, 190), (282, 190), 48, 5)
    return scene


def make_notch_mask(shape: tuple[int, int], peak: tuple[int, int], sigma: float = 2.0) -> np.ndarray:
    height, width = shape
    cy, cx = height // 2, width // 2
    y, x = np.indices(shape, dtype=np.float32)
    mask = np.ones(shape, dtype=np.float32)
    for py, px in ((cy + peak[0], cx + peak[1]), (cy - peak[0], cx - peak[1])):
        distance_squared = (y - py) ** 2 + (x - px) ** 2
        notch = 1 - np.exp(-distance_squared / (2 * sigma**2))
        mask *= notch
    return mask


def apply_mask(spectrum: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return spectrum * mask[..., None]


def rmse(first: np.ndarray, second: np.ndarray) -> float:
    difference = first.astype(np.float32) - second.astype(np.float32)
    return float(np.sqrt(np.mean(difference * difference)))


def peak_amplitude(spectrum: np.ndarray, offset: tuple[int, int]) -> float:
    cy, cx = spectrum.shape[0] // 2, spectrum.shape[1] // 2
    y, x = cy + offset[0], cx + offset[1]
    return float(cv2.magnitude(spectrum[y : y + 1, x : x + 1, 0], spectrum[y : y + 1, x : x + 1, 1])[0, 0])


def plot_profile(canvas: np.ndarray, values: list[np.ndarray], labels: list[str], colors: list[tuple[int, int, int]]) -> None:
    x0, y0, plot_w, plot_h = 78, 70, 600, 300
    cv2.rectangle(canvas, (x0, y0), (x0 + plot_w, y0 + plot_h), (95, 105, 115), 1)
    for step in (0, 64, 128, 192, 255):
        y = y0 + plot_h - int(step / 255 * plot_h)
        cv2.line(canvas, (x0, y), (x0 + plot_w, y), (57, 65, 74), 1)
    for array, label, color in zip(values, labels, colors):
        profile = array.astype(np.float32) if array.ndim == 1 else array[array.shape[0] // 2, :].astype(np.float32)
        points = []
        for index, value in enumerate(profile):
            px = x0 + int(index / (len(profile) - 1) * plot_w)
            py = y0 + plot_h - int(np.clip(value, 0, 255) / 255 * plot_h)
            points.append((px, py))
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
    legend_y = y0 + plot_h + 34
    for index, (label, color) in enumerate(zip(labels, colors)):
        x = x0 + index * 205
        cv2.line(canvas, (x, legend_y - 6), (x + 25, legend_y - 6), color, 3)
        cv2.putText(canvas, label, (x + 32, legend_y), FONT, 0.48, (222, 229, 235), 1, cv2.LINE_AA)


def dft_figure(output_dir: Path) -> float:
    image = make_scene()
    spectrum = dft_shifted(image)
    reconstruction = idft_shifted(spectrum)
    roundtrip_error = float(np.max(np.abs(reconstruction - image.astype(np.float32))))
    assert roundtrip_error < 1e-3

    tiles = [
        panel("Imagen espacial", image),
        panel("Magnitud logaritmica centrada", color_spectrum(log_magnitude(spectrum))),
        panel("Fase (matiz codifica el angulo)", phase_hsv(spectrum)),
        panel(f"IDFT: error maximo {roundtrip_error:.2g}", np.clip(reconstruction, 0, 255).astype(np.uint8)),
    ]
    figure = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
    path = output_dir / "5_Magnitud_y_fase.png"
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"No se pudo guardar {path}")
    return roundtrip_error


def notch_figure(output_dir: Path) -> dict[str, float]:
    clean = make_scene()
    height, width = clean.shape
    fy, fx = 13, 19
    y, x = np.indices(clean.shape, dtype=np.float32)
    interference = 27 * np.cos(2 * np.pi * (fx * x / width + fy * y / height) + 0.4)
    corrupted = np.clip(clean.astype(np.float32) + interference, 0, 255).astype(np.uint8)
    spectrum = dft_shifted(corrupted)
    mask = make_notch_mask(clean.shape, (fy, fx), sigma=1.8)
    filtered_spectrum = apply_mask(spectrum, mask)
    filtered_float = idft_shifted(filtered_spectrum)
    filtered = np.clip(filtered_float, 0, 255).astype(np.uint8)
    spatial = cv2.GaussianBlur(corrupted, (9, 9), 1.4, borderType=cv2.BORDER_REFLECT_101)

    before_amp = peak_amplitude(spectrum, (fy, fx))
    after_amp = peak_amplitude(filtered_spectrum, (fy, fx))
    noisy_error = rmse(clean, corrupted)
    notch_error = rmse(clean, filtered)
    spatial_error = rmse(clean, spatial)
    attenuation = after_amp / max(before_amp, 1e-9)
    assert attenuation < 0.05, f"El notch no atenuo el pico esperado: {attenuation:.3g}"
    assert notch_error < noisy_error, "El notch no redujo el error respecto a la escena limpia"

    mask_view = normalize_gray(mask)
    before_spectrum = color_spectrum(log_magnitude(spectrum))
    after_spectrum = color_spectrum(log_magnitude(filtered_spectrum))
    tiles = [
        panel("Escena limpia", clean),
        panel(f"Ruido periodico: RMSE {noisy_error:.2f}", corrupted),
        panel("Espectro antes del notch", before_spectrum),
        panel("Mascara notch simetrica", mask_view),
        panel("Espectro despues del notch", after_spectrum),
        panel(f"Salida notch: RMSE {notch_error:.2f}", filtered),
        panel(f"Filtro espacial gaussiano: RMSE {spatial_error:.2f}", spatial),
        panel("Residuo absoluto tras notch", cv2.absdiff(clean, filtered)),
    ]
    figure = np.vstack([np.hstack(tiles[i : i + 4]) for i in (0, 4)])
    path = output_dir / "5_Ruido_periodico_y_notch.png"
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"No se pudo guardar {path}")
    return {
        "rmse_ruido": noisy_error,
        "rmse_notch": notch_error,
        "rmse_gaussiano": spatial_error,
        "atenuacion_pico": attenuation,
    }


def ringing_figure(output_dir: Path) -> dict[str, float]:
    height, width = 256, 320
    edge = np.full((height, width), 58, dtype=np.float32)
    edge[:, width // 2 :] = 194
    spectrum = dft_shifted(edge)
    y, x = np.indices((height, width), dtype=np.float32)
    cy, cx = height // 2, width // 2
    radius = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    cutoff = 24.0
    ideal_mask = (radius <= cutoff).astype(np.float32)
    gaussian_mask = np.exp(-(radius**2) / (2 * (cutoff / 1.8) ** 2)).astype(np.float32)
    ideal = idft_shifted(spectrum * ideal_mask[..., None])
    gaussian = idft_shifted(spectrum * gaussian_mask[..., None])

    row = height // 2
    ideal_profile = ideal[row]
    gaussian_profile = gaussian[row]
    overshoot = max(float(ideal_profile.max() - 194), float(58 - ideal_profile.min()), 0.0)
    gaussian_overshoot = max(float(gaussian_profile.max() - 194), float(58 - gaussian_profile.min()), 0.0)
    assert overshoot > gaussian_overshoot + 0.5, "No se observo el ringing esperado del corte ideal"

    graph = np.full((460, 760, 3), (28, 35, 44), dtype=np.uint8)
    cv2.putText(graph, "Perfil sobre una arista: corte ideal y transicion gaussiana", (40, 35), FONT, 0.62, (240, 244, 247), 1, cv2.LINE_AA)
    plot_profile(
        graph,
        [edge[row], ideal_profile, gaussian_profile],
        ["entrada", "paso bajo ideal", "paso bajo gaussiano"],
        [(220, 220, 220), (40, 130, 255), (100, 220, 110)],
    )
    cv2.putText(graph, f"Sobreoscilacion ideal: {overshoot:.2f} niveles", (78, 445), FONT, 0.5, (210, 218, 226), 1, cv2.LINE_AA)

    tiles = [
        panel("Arista de entrada", normalize_gray(edge)),
        panel("Paso bajo ideal", normalize_gray(ideal)),
        panel("Paso bajo gaussiano", normalize_gray(gaussian)),
        panel("Mascara ideal", ideal_mask),
        panel("Mascara gaussiana", normalize_gray(gaussian_mask)),
        panel("Perfiles de intensidad", graph),
    ]
    figure = np.vstack([np.hstack(tiles[i : i + 3]) for i in (0, 3)])
    path = output_dir / "5_Bordes_y_ringing.png"
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"No se pudo guardar {path}")
    return {"ringing_ideal": overshoot, "ringing_gaussiano": gaussian_overshoot}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Carpeta donde guardar las cuatro figuras")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    output_dir = args.output_dir or project_root / "Figuras" / "2_Fundamentos_De_Analisis_De_Imagenes"
    output_dir.mkdir(parents=True, exist_ok=True)

    patterns_figure(output_dir)
    reconstruction_error = dft_figure(output_dir)
    notch_metrics = notch_figure(output_dir)
    ringing_metrics = ringing_figure(output_dir)
    print(f"Figuras guardadas en: {output_dir}")
    print(f"Error maximo de reconstruccion DFT/IDFT: {reconstruction_error:.3g}")
    print(f"Ruido periodico: {notch_metrics}")
    print(f"Sobreoscilacion junto a la arista: {ringing_metrics}")


if __name__ == "__main__":
    main()
