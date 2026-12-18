#!/usr/bin/env python3
"""Compara StereoBM y StereoSGBM en una escena estéreo sintética controlada."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 400, 240
MIN_DISPARITY, NUM_DISPARITIES = 0, 32
BLOCK_SIZES = (5, 11)
SCRIPT = Path(__file__).resolve()
if SCRIPT.parent.name == "python" and SCRIPT.parent.parent.name == "19_estereo":
    OUTPUT = SCRIPT.parents[2] / "assets" / "19_estereo"
else:
    OUTPUT = SCRIPT.parents[2] / "Figuras" / "8_Geometria_Multivista_Estereo_Y_Profundidad"


@dataclass
class Scene:
    left: np.ndarray
    right: np.ndarray
    truth: np.ndarray
    evaluable: np.ndarray
    region_masks: dict[str, np.ndarray]


def texture_value(x: int, y: int) -> int:
    """Hash entero determinista, idéntico en la implementación C++."""
    value = (x * 747796405 + y * 2891336453 + 277803737) & 0xFFFFFFFF
    value = (((value >> ((value >> 28) + 4)) ^ value) * 277803737) & 0xFFFFFFFF
    value = ((value >> 22) ^ value) & 0xFFFFFFFF
    return 32 + value % 192


def make_scene() -> Scene:
    left = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    truth = np.full((HEIGHT, WIDTH), 8, dtype=np.int16)
    regions = {
        "uniforme": np.zeros((HEIGHT, WIDTH), dtype=bool),
        "repetida": np.zeros((HEIGHT, WIDTH), dtype=bool),
        "objeto": np.zeros((HEIGHT, WIDTH), dtype=bool),
        "fino": np.zeros((HEIGHT, WIDTH), dtype=bool),
    }

    for y in range(HEIGHT):
        for x in range(WIDTH):
            value = texture_value(x, y)
            if 35 <= x < 125 and 38 <= y < 112:
                value = 118
                regions["uniforme"][y, x] = True
            elif 145 <= x < 225 and 38 <= y < 112:
                value = 55 if (x // 6) % 2 == 0 else 205
                regions["repetida"][y, x] = True
            if 235 <= x < 307 and 92 <= y < 192:
                value = texture_value(x + 97, y + 31)
                truth[y, x] = 16
                regions["objeto"][y, x] = True
            if 350 <= x < 357 and 62 <= y < 218:
                value = 238 if ((x + y) % 3) else 70
                truth[y, x] = 14
                regions["fino"][y, x] = True
            left[y, x] = value

    # Forward projection: a larger disparity is nearer and wins a collision.
    right = np.zeros_like(left)
    right_disparity = np.full((HEIGHT, WIDTH), -1, dtype=np.int16)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            disparity = int(truth[y, x])
            x_right = x - disparity
            if 0 <= x_right < WIDTH and disparity >= right_disparity[y, x_right]:
                right[y, x_right] = left[y, x]
                right_disparity[y, x_right] = disparity

    yy, xx = np.indices((HEIGHT, WIDTH))
    x_right = xx - truth
    inside = (xx >= 20) & (xx < WIDTH - 20) & (x_right >= 20) & (x_right < WIDTH - 20)
    visible = np.zeros_like(inside)
    rows, cols = np.nonzero(inside)
    visible[rows, cols] = right_disparity[rows, x_right[rows, cols]] == truth[rows, cols]
    evaluable = inside & visible
    return Scene(left, right, truth.astype(np.float32), evaluable, regions)


def make_matchers() -> list[tuple[str, int, cv2.StereoMatcher]]:
    matchers: list[tuple[str, int, cv2.StereoMatcher]] = []
    for block_size in BLOCK_SIZES:
        bm = cv2.StereoBM_create(numDisparities=NUM_DISPARITIES, blockSize=block_size)
        bm.setMinDisparity(MIN_DISPARITY)
        bm.setPreFilterSize(9)
        bm.setPreFilterCap(31)
        bm.setTextureThreshold(0)
        bm.setUniquenessRatio(10)
        bm.setSpeckleWindowSize(0)
        bm.setDisp12MaxDiff(1)
        matchers.append(("StereoBM", block_size, bm))

        sgbm = cv2.StereoSGBM_create(
            minDisparity=MIN_DISPARITY,
            numDisparities=NUM_DISPARITIES,
            blockSize=block_size,
            P1=8 * block_size * block_size,
            P2=32 * block_size * block_size,
            disp12MaxDiff=1,
            preFilterCap=31,
            uniquenessRatio=10,
            speckleWindowSize=0,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM,
        )
        matchers.append(("StereoSGBM", block_size, sgbm))
    return matchers


def evaluate(raw_disparity: np.ndarray, scene: Scene) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    # OpenCV BM/SGBM return CV_16S values with four fractional bits.
    disparity = raw_disparity.astype(np.float32) / 16.0
    valid = (raw_disparity > (MIN_DISPARITY - 1) * 16)
    valid &= (disparity >= MIN_DISPARITY) & (disparity < MIN_DISPARITY + NUM_DISPARITIES)
    scored = valid & scene.evaluable
    errors = np.abs(disparity - scene.truth)
    denominator = int(scene.evaluable.sum())
    count = int(scored.sum())
    scored_errors = errors[scored]
    metrics = {
        "muestras_referencia": denominator,
        "cobertura_pct": 100.0 * count / denominator if denominator else 0.0,
        "error_medio_px": float(scored_errors.mean()) if count else float("nan"),
        "error_p90_px": float(np.percentile(scored_errors, 90)) if count else float("nan"),
        "acierto_1px_pct_referencia": 100.0 * float(np.count_nonzero(scored & (errors <= 1.0))) / denominator if denominator else 0.0,
    }
    return disparity, valid, metrics


def write_metrics(rows: list[dict[str, object]], path: Path) -> None:
    fields = ["metodo", "tamano_ventana_px", "rango_disparidad_px", "muestras_referencia",
              "cobertura_pct", "error_medio_px", "error_p90_px", "acierto_1px_pct_referencia"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def create_figure(scene: Scene, results: list[dict[str, object]], path: Path) -> None:
    panel_width, panel_height, header_height = 400, 240, 40
    title_height, footer_height = 44, 60
    canvas = np.full((title_height + 3 * (panel_height + header_height) + footer_height,
                      panel_width * 4, 3), 248, dtype=np.uint8)
    cv2.putText(canvas, "Correspondencia estereo: metodos, ventana y limites",
                (24, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)

    def caption(image: np.ndarray, title: str) -> np.ndarray:
        tile = np.full((panel_height + header_height, panel_width, 3), 250, dtype=np.uint8)
        cv2.putText(tile, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (20, 20, 20), 1, cv2.LINE_AA)
        resized = cv2.resize(image, (panel_width, panel_height), interpolation=cv2.INTER_NEAREST)
        tile[header_height:] = resized
        return tile

    left = cv2.cvtColor(scene.left, cv2.COLOR_GRAY2BGR)
    regions = [(35, 38, 125, 112, "uniforme", (255, 220, 0)),
               (145, 38, 225, 112, "repetido", (0, 190, 255)),
               (235, 92, 307, 192, "objeto", (190, 40, 255)),
               (350, 62, 357, 218, "fino", (80, 255, 80))]
    for x0, y0, x1, y1, label, color in regions:
        cv2.rectangle(left, (x0, y0), (x1, y1), color, 1)
        cv2.putText(left, label, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, color, 1, cv2.LINE_AA)
    panels = [
        caption(left, "Izquierda rectificada: textura, repeticion, oclusion y borde"),
        caption(cv2.cvtColor(scene.right, cv2.COLOR_GRAY2BGR), "Derecha: imagen sintetizada por proyeccion"),
    ]

    def color_map(values: np.ndarray, valid: np.ndarray, maximum: float, palette: int) -> np.ndarray:
        scaled = np.clip(values * (255.0 / maximum), 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(scaled, palette)
        colored[~valid] = (28, 28, 28)
        return colored

    panels.append(caption(color_map(scene.truth, scene.evaluable, 32, cv2.COLORMAP_TURBO),
                          "Verdad de terreno: disparidad 0-32 px"))
    mask_image = np.where(scene.evaluable, 255, 24).astype(np.uint8)
    panels.append(caption(cv2.cvtColor(mask_image, cv2.COLOR_GRAY2BGR),
                          "Referencia puntuable: visible y lejos de bordes"))

    for result in results:
        metrics = result["metrics"]
        disparity = result["disparity"]
        valid = result["valid"]
        name = f"{result['metodo']} ventana={result['block']} px"
        panels.append(caption(color_map(disparity, valid, 32, cv2.COLORMAP_TURBO),
                              f"{name} | cobertura {metrics['cobertura_pct']:.1f}% | "
                              f"MAE {metrics['error_medio_px']:.2f} px"))
        scored = valid & scene.evaluable
        errors = np.abs(disparity - scene.truth)
        panels.append(caption(color_map(errors, scored, 8, cv2.COLORMAP_MAGMA),
                              f"Error absoluto 0-8 px | p90 {metrics['error_p90_px']:.2f} px"))

    row_y = title_height
    for row in range(3):
        for col in range(4):
            tile = panels[row * 4 + col]
            y0, x0 = row_y + row * (panel_height + header_height), col * panel_width
            canvas[y0:y0 + tile.shape[0], x0:x0 + tile.shape[1]] = tile
    footer_y = title_height + 3 * (panel_height + header_height) + 22
    cv2.putText(canvas, "Disparidad: escala compartida 0-32 px. Error: 0-8 px. Negro: invalido/no puntuable.",
                (20, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, "El error se mide solo en correspondencias visibles conocidas; los ocluidos no se penalizan.",
                (20, footer_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f"No se pudo escribir la figura: {path}")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scene = make_scene()
    rows: list[dict[str, object]] = []
    results: list[dict[str, object]] = []
    for method, block_size, matcher in make_matchers():
        raw = matcher.compute(scene.left, scene.right)
        disparity, valid, metrics = evaluate(raw, scene)
        result = {"metodo": method, "block": block_size, "disparity": disparity,
                  "valid": valid, "metrics": metrics}
        results.append(result)
        rows.append({
            "metodo": method,
            "tamano_ventana_px": block_size,
            "rango_disparidad_px": f"{MIN_DISPARITY}..{MIN_DISPARITY + NUM_DISPARITIES - 1}",
            **metrics,
        })

    write_metrics(rows, OUTPUT / "3_metricas_disparidad.csv")
    create_figure(scene, results, OUTPUT / "3_comparacion_disparidad.png")
    print(f"OpenCV {cv2.__version__}; referencia evaluable: {int(scene.evaluable.sum())} px")
    for row in rows:
        print(f"{row['metodo']} ventana={row['tamano_ventana_px']}: "
              f"cobertura={row['cobertura_pct']:.2f}%, "
              f"MAE={row['error_medio_px']:.3f} px, p90={row['error_p90_px']:.3f} px")
    print(f"Figura y CSV: {OUTPUT}")


if __name__ == "__main__":
    main()
