#!/usr/bin/env python3
"""Demuestra kernels, correlación/convolución, bordes y matching de plantillas."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


WIDTH = 520
HEIGHT = 360
FONT = cv2.FONT_HERSHEY_SIMPLEX


def correlate_manual(
    image: np.ndarray, kernel: np.ndarray, border_type: int, *, convolution: bool = False
) -> np.ndarray:
    """Aplica un kernel impar con bucles y extrapolación explícita de bordes."""
    if kernel.ndim != 2 or any(size % 2 == 0 for size in kernel.shape):
        raise ValueError("El ejemplo requiere un kernel 2D de dimensiones impares")
    radius_y, radius_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = cv2.copyMakeBorder(
        image.astype(np.float32), radius_y, radius_y, radius_x, radius_x, border_type
    )
    weights = np.flip(kernel) if convolution else kernel
    output = np.zeros(image.shape, dtype=np.float32)
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            patch = padded[y : y + kernel.shape[0], x : x + kernel.shape[1]]
            output[y, x] = np.sum(patch * weights)
    return output


def draw_matrix(canvas: np.ndarray, matrix: np.ndarray, origin: tuple[int, int], cell: int = 78) -> None:
    x0, y0 = origin
    rows, cols = matrix.shape
    for row in range(rows):
        for col in range(cols):
            x, y = x0 + col * cell, y0 + row * cell
            cv2.rectangle(canvas, (x, y), (x + cell, y + cell), (70, 83, 96), 1)
            value = f"{matrix[row, col]:g}"
            size = cv2.getTextSize(value, FONT, 0.62, 1)[0]
            cv2.putText(canvas, value, (x + (cell - size[0]) // 2, y + cell // 2 + 6), FONT, 0.62, (235, 239, 242), 1, cv2.LINE_AA)


def panel(title: str, image: np.ndarray, size: tuple[int, int] = (WIDTH, HEIGHT)) -> np.ndarray:
    width, height = size
    if image.ndim == 2:
        shown = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        shown = image.copy()
    scale = min((width - 28) / shown.shape[1], (height - 72) / shown.shape[0])
    resized = cv2.resize(shown, (max(1, int(shown.shape[1] * scale)), max(1, int(shown.shape[0] * scale))), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), (29, 35, 43), dtype=np.uint8)
    title_size = cv2.getTextSize(title, FONT, 0.62, 1)[0]
    cv2.putText(canvas, title, ((width - title_size[0]) // 2, 34), FONT, 0.62, (240, 244, 247), 1, cv2.LINE_AA)
    x, y = (width - resized.shape[1]) // 2, 58 + (height - 66 - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def normalize_gray(image: np.ndarray) -> np.ndarray:
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def signed_heatmap(image: np.ndarray) -> np.ndarray:
    limit = max(float(np.max(np.abs(image))), 1e-6)
    scaled = np.clip(image / limit, -1.0, 1.0)
    magnitude = (np.abs(scaled) * 255).astype(np.uint8)
    blue = np.where(scaled < 0, magnitude, 0).astype(np.uint8)
    red = np.where(scaled > 0, magnitude, 0).astype(np.uint8)
    green = (magnitude // 5).astype(np.uint8)
    return cv2.merge((blue, green, red))


def make_filter_scene() -> np.ndarray:
    y, x = np.indices((240, 320))
    scene = 42 + (x * 0.20) + (y * 0.08)
    scene += 8 * np.sin(x / 8.0) * np.sin(y / 11.0)
    scene = np.clip(scene, 0, 255).astype(np.uint8)
    cv2.rectangle(scene, (40, 42), (154, 174), 182, -1)
    cv2.rectangle(scene, (66, 66), (128, 148), 78, -1)
    cv2.circle(scene, (236, 104), 42, 225, -1)
    cv2.line(scene, (190, 202), (286, 202), 205, 5)
    cv2.line(scene, (238, 158), (238, 245), 205, 5)
    rng = np.random.default_rng(20261216)
    noise = rng.normal(0, 5, size=scene.shape).astype(np.float32)
    return np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def kernel_figure(output_dir: Path) -> dict[str, float]:
    patch = np.array([[1, 2, 0], [4, 3, 5], [2, 1, 6]], dtype=np.float32)
    kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
    flipped = np.flip(kernel)
    corr_value = float(np.sum(patch * kernel))
    conv_value = float(np.sum(patch * flipped))

    canvas = np.full((490, 1580, 3), (29, 35, 43), dtype=np.uint8)
    title = "La correlacion conserva el kernel; la convolucion lo invierte en ambos ejes"
    ts = cv2.getTextSize(title, FONT, 0.8, 2)[0]
    cv2.putText(canvas, title, ((canvas.shape[1] - ts[0]) // 2, 45), FONT, 0.8, (240, 244, 247), 2, cv2.LINE_AA)
    labels = ["Ventana de imagen", "Kernel K", "Kernel invertido K*", "Respuestas sobre la ventana"]
    matrices = [patch, kernel, flipped]
    origins = [(75, 120), (485, 120), (895, 120)]
    for label, matrix, origin in zip(labels[:3], matrices, origins):
        cv2.putText(canvas, label, (origin[0], 92), FONT, 0.66, (190, 205, 218), 1, cv2.LINE_AA)
        draw_matrix(canvas, matrix, origin, 100)
    cv2.putText(canvas, f"corr(image, K) = {corr_value:g}", (1280, 200), FONT, 0.68, (91, 211, 170), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"conv(image, K) = {conv_value:g}", (1280, 250), FONT, 0.68, (255, 190, 92), 2, cv2.LINE_AA)
    cv2.putText(canvas, "K suma 0: responde a cambios", (75, 455), FONT, 0.66, (196, 205, 215), 1, cv2.LINE_AA)
    cv2.putText(canvas, "En un kernel simetrico, K* = K", (785, 455), FONT, 0.66, (196, 205, 215), 1, cv2.LINE_AA)
    path = output_dir / "4_Kernel_Correlacion_Convolucion.png"
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")
    return {"correlacion": corr_value, "convolucion": conv_value}


def filter_figure(output_dir: Path) -> dict[str, float]:
    scene = make_filter_scene()
    box = np.ones((5, 5), dtype=np.float32) / 25.0
    laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    edge_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    smoothed = cv2.filter2D(scene.astype(np.float32), cv2.CV_32F, box, borderType=cv2.BORDER_REFLECT_101)
    lap_response = cv2.filter2D(scene.astype(np.float32), cv2.CV_32F, laplacian, borderType=cv2.BORDER_REFLECT_101)
    edge_response = cv2.filter2D(scene.astype(np.float32), cv2.CV_32F, edge_x, borderType=cv2.BORDER_REFLECT_101)

    # Un gaussiano separable produce la misma respuesta, salvo redondeo numérico.
    vector = cv2.getGaussianKernel(7, 1.2, cv2.CV_32F)
    gaussian_2d = vector @ vector.T
    direct = cv2.filter2D(scene.astype(np.float32), cv2.CV_32F, gaussian_2d, borderType=cv2.BORDER_REFLECT_101)
    separable = cv2.sepFilter2D(scene.astype(np.float32), cv2.CV_32F, vector, vector, borderType=cv2.BORDER_REFLECT_101)
    max_separable_error = float(np.max(np.abs(direct - separable)))
    assert max_separable_error < 2e-3

    tiles = [
        panel("Entrada sintetica", scene),
        panel("Kernel de suma 1: suaviza", normalize_gray(smoothed)),
        panel("Kernel de suma 0: Laplaciano", signed_heatmap(lap_response)),
        panel("Kernel direccional: cambios en x", signed_heatmap(edge_response)),
    ]
    figure = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    path = output_dir / "4_Respuestas_De_Kernels.png"
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"No se pudo guardar {path}")
    return {
        "suma_kernel_media": float(box.sum()),
        "suma_kernel_laplaciano": float(laplacian.sum()),
        "error_gaussiano_separable": max_separable_error,
    }


def border_figure(output_dir: Path) -> dict[str, float]:
    image = np.array(
        [[20, 40, 60, 80, 100], [35, 55, 75, 95, 115], [50, 70, 90, 110, 130], [65, 85, 105, 125, 145]],
        dtype=np.uint8,
    )
    kernel = np.ones((3, 3), dtype=np.float32) / 9.0
    modes = [
        ("Constante 0", cv2.BORDER_CONSTANT),
        ("Replicar", cv2.BORDER_REPLICATE),
        ("Reflejar sin repetir borde", cv2.BORDER_REFLECT_101),
    ]
    values = {}
    canvas = np.full((550, 1580, 3), (29, 35, 43), dtype=np.uint8)
    cv2.putText(canvas, "El mismo kernel usa muestras distintas al calcular el pixel de la esquina", (55, 48), FONT, 0.78, (240, 244, 247), 2, cv2.LINE_AA)
    draw_matrix(canvas, image.astype(np.float32), (55, 126), 66)
    cv2.putText(canvas, "Imagen (4x5)", (55, 101), FONT, 0.62, (190, 205, 218), 1, cv2.LINE_AA)
    for index, (name, border_type) in enumerate(modes):
        x0 = 490 + index * 355
        padded = cv2.copyMakeBorder(image, 1, 1, 1, 1, border_type, value=0)
        patch = padded[0:3, 0:3].astype(np.float32)
        response = float(np.sum(patch * kernel))
        values[name] = response
        cv2.putText(canvas, name, (x0, 110), FONT, 0.62, (190, 205, 218), 1, cv2.LINE_AA)
        draw_matrix(canvas, patch, (x0, 130), 86)
        cv2.putText(canvas, f"media en la esquina = {response:.1f}", (x0, 432), FONT, 0.56, (91, 211, 170), 1, cv2.LINE_AA)
    assert len(set(values.values())) == 3
    path = output_dir / "4_Tratamiento_De_Borde.png"
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")
    return values


def make_template(size: int = 67) -> np.ndarray:
    template = np.full((size, size), 72, dtype=np.uint8)
    cv2.rectangle(template, (5, 5), (size - 6, size - 6), 190, 3)
    cv2.circle(template, (22, 23), 10, 235, -1)
    cv2.line(template, (42, 14), (42, 47), 28, 5)
    cv2.line(template, (33, 47), (52, 47), 28, 5)
    cv2.rectangle(template, (14, 43), (25, 53), 130, -1)
    return template


def make_match_scene(template: np.ndarray, variant: str) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = 300, 440
    y, x = np.indices((height, width))
    base = 62 + 0.035 * x + 0.025 * y + 5 * np.sin(x / 21) * np.cos(y / 17)
    base = np.clip(base, 0, 255).astype(np.uint8)
    cv2.rectangle(base, (32, 35), (86, 93), 112, 2)
    cv2.circle(base, (360, 57), 20, 100, 2)
    x0, y0 = 190, 132
    patch = template
    if variant == "escala y giro":
        patch_size = 90
        matrix = cv2.getRotationMatrix2D((template.shape[1] / 2, template.shape[0] / 2), 24, 1.22)
        matrix[0, 2] += (patch_size - template.shape[1]) / 2
        matrix[1, 2] += (patch_size - template.shape[0]) / 2
        patch = cv2.warpAffine(template, matrix, (patch_size, patch_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=72)
        x0, y0 = 185, 125
    elif variant == "posicion distinta":
        x0, y0 = 310, 180
    view = base.copy()
    view[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]] = patch
    if variant == "brillo global":
        view = np.clip(view.astype(np.float32) * 0.72 + 38, 0, 255).astype(np.uint8)
    return view, (x0, y0, patch.shape[1], patch.shape[0])


def match_figure(output_dir: Path) -> dict[str, tuple[tuple[int, int], float]]:
    template = make_template()
    variants = ["original", "posicion distinta", "brillo global", "escala y giro"]
    labels = [
        "Apariencia original",
        "Posicion distinta",
        "Brillo global: 0.72 * I + 38",
        "Plantilla girada y escalada",
    ]
    panels = []
    measurements = {}
    scores = []
    for variant, label in zip(variants, labels):
        scene, expected = make_match_scene(template, variant)
        response = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED)
        _, max_value, _, max_location = cv2.minMaxLoc(response)
        measurements[variant] = (max_location, float(max_value))
        scores.append(float(max_value))
        view = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(view, expected[:2], (expected[0] + expected[2], expected[1] + expected[3]), (0, 0, 255), 2)
        cv2.rectangle(view, max_location, (max_location[0] + template.shape[1], max_location[1] + template.shape[0]), (40, 230, 120), 2)
        cv2.putText(view, "Rojo: objetivo; verde: maximo", (8, 20), FONT, 0.48, (240, 244, 247), 1, cv2.LINE_AA)
        heat = cv2.applyColorMap(normalize_gray(response), cv2.COLORMAP_TURBO)
        cv2.circle(heat, max_location, 6, (255, 255, 255), -1)
        scene_tile = panel(label, view, (520, 360))
        heat_tile = panel(f"Mapa CCOEFF_NORMED - maximo {max_value:.3f}", heat, (520, 360))
        panels.append(np.hstack([scene_tile, heat_tile]))
        if variant != "escala y giro":
            assert max_location == expected[:2], f"Máximo inesperado para {variant}: {max_location} != {expected[:2]}"
    assert measurements["brillo global"][1] > 0.98
    assert measurements["escala y giro"][1] < measurements["original"][1] - 0.08
    figure = np.vstack(panels)
    path = output_dir / "4_Mapas_De_Correlacion_De_Plantilla.png"
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"No se pudo guardar {path}")
    return measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Carpeta donde guardar las cuatro figuras")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    output_dir = args.output_dir or project_root / "Figuras" / "2_Fundamentos_De_Analisis_De_Imagenes"
    output_dir.mkdir(parents=True, exist_ok=True)

    kernel_result = kernel_figure(output_dir)
    filter_result = filter_figure(output_dir)
    border_result = border_figure(output_dir)
    match_result = match_figure(output_dir)

    print(f"Figuras guardadas en: {output_dir}")
    print(f"Respuestas sobre la ventana: {kernel_result}")
    print(f"Suma kernel media/Laplaciano: {filter_result['suma_kernel_media']:.1f}/{filter_result['suma_kernel_laplaciano']:.1f}")
    print(f"Error máximo filtro gaussiano separable/directo: {filter_result['error_gaussiano_separable']:.3g}")
    print(f"Medias en esquina según el borde: {border_result}")
    print(f"Máximos NCC normalizada: {match_result}")


if __name__ == "__main__":
    main()
