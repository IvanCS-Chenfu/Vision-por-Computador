#!/usr/bin/env python3
"""Compara umbrales de color sobre una escena sintética y reproducible."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


WIDTH = 640
HEIGHT = 360
TILE_WIDTH = 256
TILE_HEIGHT = 184


def hsv_color(hue: int, saturation: int, value: int) -> tuple[int, int, int]:
    pixel = np.uint8([[[hue, saturation, value]]])
    bgr = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(channel) for channel in bgr)


def make_scene() -> np.ndarray:
    """Dibuja piezas rojas, distractores, una región gris y un reflejo."""
    scene = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for x in range(WIDTH):
        background = 188 - int(24 * x / (WIDTH - 1))
        scene[:, x] = (background, background + 4, background + 8)

    red_low = hsv_color(2, 230, 225)
    red_high = hsv_color(177, 230, 225)
    object_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.circle(scene, (175, 178), 112, (38, 42, 48), thickness=-1)
    cv2.circle(object_mask, (175, 178), 104, 255, thickness=-1)
    scene[object_mask > 0] = red_low
    right_half = np.zeros_like(object_mask)
    right_half[:, 175:] = 255
    scene[(object_mask > 0) & (right_half > 0)] = red_high
    cv2.ellipse(scene, (140, 132), (27, 11), -18, 0, 360, (238, 238, 242), thickness=-1)

    green = hsv_color(60, 205, 210)
    blue = hsv_color(112, 210, 210)
    cv2.rectangle(scene, (450, 218), (590, 322), green, thickness=-1)
    cv2.rectangle(scene, (450, 72), (590, 175), blue, thickness=-1)

    # La variación de pocos niveles entre canales crea un matiz inestable con S baja.
    rng = np.random.default_rng(20261216)
    neutral = np.full((82, 118, 3), 150, dtype=np.int16)
    neutral += rng.integers(-4, 5, size=neutral.shape, dtype=np.int16)
    scene[80:162, 305:423] = np.clip(neutral, 0, 255).astype(np.uint8)
    cv2.rectangle(scene, (305, 80), (422, 161), (45, 45, 45), thickness=2)

    # Sombra suave sobre parte de la pieza roja.
    shadow = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    polygon = np.array([[70, 220], [260, 205], [355, 355], [45, 355]], dtype=np.int32)
    cv2.fillPoly(shadow, [polygon], 255)
    scene[shadow > 0] = (scene[shadow > 0].astype(np.float32) * 0.63).astype(np.uint8)
    return scene


def vary_illumination(scene: np.ndarray) -> np.ndarray:
    """Aplica un gradiente de luz y un dominante cálido a la misma escena."""
    horizontal_gain = np.linspace(0.52, 1.08, WIDTH, dtype=np.float32)[None, :, None]
    warm_gain = np.array([0.88, 1.0, 1.13], dtype=np.float32)[None, None, :]
    changed = scene.astype(np.float32) * horizontal_gain * warm_gain
    return np.clip(changed, 0, 255).astype(np.uint8)


def red_masks(scene: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(scene, cv2.COLOR_BGR2LAB)

    # El BGR está ordenado como azul, verde y rojo en las llamadas de OpenCV.
    bgr_box = cv2.inRange(
        scene,
        np.array([0, 0, 90], dtype=np.uint8),
        np.array([100, 120, 255], dtype=np.uint8),
    )

    # En HSV de 8 bits el rojo puede quedar a ambos lados del ciclo del matiz.
    red_near_zero = cv2.inRange(
        hsv,
        np.array([0, 0, 40], dtype=np.uint8),
        np.array([10, 255, 255], dtype=np.uint8),
    )
    red_near_wrap = cv2.inRange(
        hsv,
        np.array([170, 0, 40], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )
    hue_only = cv2.bitwise_or(red_near_zero, red_near_wrap)

    # La saturación mínima evita aceptar matices arbitrarios en píxeles grises.
    saturation_ok = cv2.inRange(hsv[:, :, 1], 70, 255)
    hsv_with_saturation = cv2.bitwise_and(hue_only, saturation_ok)

    # En Lab uint8, a* está desplazado para representar valores negativos.
    lab_a_red = cv2.inRange(
        lab,
        np.array([25, 158, 0], dtype=np.uint8),
        np.array([255, 255, 255], dtype=np.uint8),
    )
    return {
        "BGR directo": bgr_box,
        "HSV H solo": hue_only,
        "HSV H + S": hsv_with_saturation,
        "Lab a*": lab_a_red,
    }


def make_tile(image: np.ndarray, label: str, is_mask: bool = False) -> np.ndarray:
    if is_mask or image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    resized = cv2.resize(image, (TILE_WIDTH, TILE_HEIGHT - 30), interpolation=cv2.INTER_AREA)
    tile = np.full((TILE_HEIGHT, TILE_WIDTH, 3), 248, dtype=np.uint8)
    tile[30:, :] = resized
    cv2.putText(tile, label, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (25, 42, 58), 1, cv2.LINE_AA)
    return tile


def save_channel_figure(scene: np.ndarray, output_path: Path) -> None:
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(scene, cv2.COLOR_BGR2LAB)

    # Colorear H con saturación/valor máximos facilita ver el ciclo; S y V se ven en gris.
    hue_view = cv2.cvtColor(
        cv2.merge((hsv[:, :, 0], np.full_like(hsv[:, :, 0], 255), np.full_like(hsv[:, :, 0], 255))),
        cv2.COLOR_HSV2BGR,
    )
    panels = [
        make_tile(scene, "Entrada BGR"),
        make_tile(gray, "Gris"),
        make_tile(hue_view, "Matiz H (coloreado)"),
        make_tile(hsv[:, :, 1], "Saturacion S"),
        make_tile(hsv[:, :, 2], "Valor V"),
        make_tile(lab[:, :, 0], "Luminosidad L*"),
        make_tile(lab[:, :, 1], "Canal a* (128 neutro)"),
        make_tile(lab[:, :, 2], "Canal b* (128 neutro)"),
    ]
    figure = np.vstack((np.hstack(panels[:4]), np.hstack(panels[4:])))
    write_image(output_path, figure)


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"No se pudo guardar la imagen: {path}")


def main() -> int:
    script_root = Path(__file__).resolve().parents[2]
    if script_root.name == "OpenCV":
        # Estructura del repositorio GitHub publicado.
        default_output = script_root / "assets" / "05_color_histogramas"
    else:
        # Estructura didáctica local de este workspace.
        default_output = script_root / "Figuras" / "2_Fundamentos_De_Analisis_De_Imagenes"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help="Carpeta donde se guardan las entradas y figuras generadas.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    constant_light = make_scene()
    varied_light = vary_illumination(constant_light)
    write_image(args.output_dir / "1_Escena_Luz_Constante.png", constant_light)
    write_image(args.output_dir / "1_Escena_Luz_Variable.png", varied_light)

    result_tiles: list[np.ndarray] = []
    for label, scene in (("Luz constante", constant_light), ("Luz variable", varied_light)):
        result_tiles.append(make_tile(scene, f"{label}: escena"))
        for mask_name, mask in red_masks(scene).items():
            result_tiles.append(make_tile(mask, f"{label}: {mask_name}", is_mask=True))

    # Dos filas comparables: cada columna aplica el mismo criterio a la misma escena.
    rows = [np.hstack(result_tiles[:5]), np.hstack(result_tiles[5:])]
    write_image(args.output_dir / "1_Resultados_Umbrales_Color.png", np.vstack(rows))
    save_channel_figure(constant_light, args.output_dir / "1_Canales_Espacios_Color.png")

    print(f"Entradas y resultados guardados en: {args.output_dir}")
    print("Entrada: BGR de 8 bits; HSV de OpenCV usa H 0-179 y S/V 0-255.")
    print("Las máscaras son parámetros didácticos para esta escena, no umbrales universales.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
