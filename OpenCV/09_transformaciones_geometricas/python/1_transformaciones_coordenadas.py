#!/usr/bin/env python3
"""Visualiza transformaciones de puntos, warping y actualización de coordenadas."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
WIDTH, HEIGHT = 640, 480
SCALE = 1.2
CROP_X, CROP_Y, CROP_W, CROP_H = 20, 20, 600, 440
SRC_CORNERS = np.float32(((80, 60), (560, 50), (570, 400), (70, 410)))
AFFINE_DST = np.float32(((100, 90), (550, 70), (150, 410)))
PERSPECTIVE_DST = np.float32(((95, 95), (545, 45), (590, 420), (45, 385)))
LANDMARKS = (
    ("A", (160.0, 130.0)), ("B", (300.0, 120.0)), ("C", (470.0, 140.0)),
    ("D", (170.0, 310.0)), ("E", (330.0, 300.0)), ("F", (480.0, 320.0)),
)


def make_scene() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), (248, 248, 246), dtype=np.uint8)
    for x in range(40, WIDTH, 40):
        cv2.line(image, (x, 0), (x, HEIGHT - 1), (221, 224, 225), 1)
    for y in range(40, HEIGHT, 40):
        cv2.line(image, (0, y), (WIDTH - 1, y), (221, 224, 225), 1)

    # Una tarjeta plana con borde oblicuo y patrón interior hace visible el remuestreo.
    card = np.array(((205, 155), (425, 145), (445, 295), (190, 305)), dtype=np.int32)
    cv2.fillConvexPoly(image, card, (205, 225, 238))
    cv2.polylines(image, [card], True, (65, 75, 85), 3, cv2.LINE_AA)
    for i in range(1, 6):
        fraction = i / 6.0
        top = card[0] * (1.0 - fraction) + card[1] * fraction
        bottom = card[3] * (1.0 - fraction) + card[2] * fraction
        cv2.line(image, tuple(np.round(top).astype(int)), tuple(np.round(bottom).astype(int)), (118, 144, 162), 1)
    for i in range(1, 4):
        fraction = i / 4.0
        left = card[0] * (1.0 - fraction) + card[3] * fraction
        right = card[1] * (1.0 - fraction) + card[2] * fraction
        cv2.line(image, tuple(np.round(left).astype(int)), tuple(np.round(right).astype(int)), (118, 144, 162), 1)

    origin = (40, 430)
    cv2.arrowedLine(image, origin, (125, 430), (40, 70, 210), 2, tipLength=0.15)
    cv2.arrowedLine(image, origin, (40, 345), (40, 70, 210), 2, tipLength=0.15)
    cv2.putText(image, "x = columnas", (130, 435), FONT, 0.42, (40, 50, 60), 1, cv2.LINE_AA)
    cv2.putText(image, "y = filas", (45, 340), FONT, 0.42, (40, 50, 60), 1, cv2.LINE_AA)
    cv2.putText(image, "Plano de referencia", (205, 225), FONT, 0.48, (35, 45, 55), 1, cv2.LINE_AA)
    return image


def map_points(matrix: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points_h = np.column_stack((points.astype(np.float64), np.ones(len(points))))
    mapped_h = (matrix.astype(np.float64) @ points_h.T).T
    valid = np.abs(mapped_h[:, 2]) > 1e-12
    mapped = np.full((len(points), 2), np.nan, dtype=np.float64)
    mapped[valid] = mapped_h[valid, :2] / mapped_h[valid, 2, None]
    return mapped, valid


def as_homogeneous(affine: np.ndarray) -> np.ndarray:
    return np.vstack((affine.astype(np.float64), (0.0, 0.0, 1.0)))


def annotate(image: np.ndarray, points: np.ndarray, labels: list[str], color: tuple[int, int, int]) -> np.ndarray:
    result = image.copy()
    for point, label in zip(points, labels):
        if not np.all(np.isfinite(point)):
            continue
        x, y = np.round(point).astype(int)
        if 5 <= x < result.shape[1] - 5 and 5 <= y < result.shape[0] - 5:
            cv2.drawMarker(result, (x, y), color, cv2.MARKER_CROSS, 13, 2, cv2.LINE_AA)
            cv2.putText(result, label, (x + 7, y - 6), FONT, 0.46, color, 1, cv2.LINE_AA)
    return result


def tile(title: str, image: np.ndarray, size: tuple[int, int] = (430, 300)) -> np.ndarray:
    width, height = size
    factor = min((width - 18) / image.shape[1], (height - 50) / image.shape[0])
    shown = cv2.resize(image, (max(1, round(image.shape[1] * factor)),
                               max(1, round(image.shape[0] * factor))), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), (31, 39, 48), dtype=np.uint8)
    cv2.putText(canvas, title, (10, 25), FONT, 0.48, (244, 246, 248), 1, cv2.LINE_AA)
    x = (width - shown.shape[1]) // 2
    y = 38 + (height - 42 - shown.shape[0]) // 2
    canvas[y:y + shown.shape[0], x:x + shown.shape[1]] = shown
    return canvas


def transformation_figure(scene: np.ndarray, affine: np.ndarray, homography: np.ndarray,
                          source_points: np.ndarray, labels: list[str], path: Path) -> None:
    affine_points, _ = map_points(as_homogeneous(affine), source_points)
    projective_points, _ = map_points(homography, source_points)
    affine_image = cv2.warpAffine(scene, affine, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(232, 232, 232))
    projective_image = cv2.warpPerspective(scene, homography, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=(232, 232, 232))

    x0, y0, crop_w, crop_h = CROP_X, CROP_Y, CROP_W, CROP_H
    cropped = projective_image[y0:y0 + crop_h, x0:x0 + crop_w]
    scale_affine = np.float64(((SCALE, 0.0, 0.0), (0.0, SCALE, 0.0)))
    scaled = cv2.warpAffine(cropped, scale_affine, (round(crop_w * SCALE), round(crop_h * SCALE)),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(232, 232, 232))
    crop_points = projective_points - np.array((x0, y0), dtype=np.float64)
    scaled_points = crop_points * SCALE

    tiles = [
        tile("Entrada: x=columna, y=fila", annotate(scene, source_points, labels, (35, 80, 225))),
        tile("Afin: 3 pares de puntos", annotate(affine_image, affine_points, labels, (210, 70, 35))),
        tile("Proyectiva: 4 esquinas", annotate(projective_image, projective_points, labels, (40, 155, 70))),
        tile("Recorte despues de H", annotate(cropped, crop_points, labels, (40, 155, 70))),
        tile("Escala x1.2 tras recortar", annotate(scaled, scaled_points, labels, (165, 60, 170))),
    ]
    canvas = np.full((620, 1320, 3), (24, 30, 38), dtype=np.uint8)
    positions = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1))
    for panel_image, (column, row) in zip(tiles, positions):
        x, y = 10 + column * 435, 10 + row * 305
        canvas[y:y + panel_image.shape[0], x:x + panel_image.shape[1]] = panel_image
    cv2.putText(canvas, "Composicion de coordenadas", (895, 360), FONT, 0.52, (244, 246, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, "p1 = H * p", (895, 405), FONT, 0.5, (210, 220, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "p2 = T_recorte * p1", (895, 440), FONT, 0.5, (210, 220, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "p3 = S * p2", (895, 475), FONT, 0.5, (210, 220, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "H_total = S * T * H", (895, 525), FONT, 0.5, (135, 205, 250), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def interpolation_figure(scene: np.ndarray, homography: np.ndarray, path: Path) -> None:
    nearest = cv2.warpPerspective(scene, homography, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(232, 232, 232))
    linear = cv2.warpPerspective(scene, homography, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(232, 232, 232))
    # La perspectiva coloca el borde superior de la tarjeta cerca de esta zona; la ampliación deja ver píxeles nuevos.
    x0, y0, crop_w, crop_h = 190, 140, 230, 115
    nearest_detail = cv2.resize(nearest[y0:y0 + crop_h, x0:x0 + crop_w], (460, 230), interpolation=cv2.INTER_NEAREST)
    linear_detail = cv2.resize(linear[y0:y0 + crop_h, x0:x0 + crop_w], (460, 230), interpolation=cv2.INTER_NEAREST)
    tiles = [
        tile("warpPerspective + vecino cercano", nearest),
        tile("warpPerspective + bilineal", linear),
        tile("Detalle del vecino cercano (ampliado)", nearest_detail),
        tile("Detalle bilineal (ampliado sin reinterpolar)", linear_detail),
    ]
    canvas = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_rows(affine: np.ndarray, homography: np.ndarray) -> list[dict[str, str]]:
    names = [name for name, _ in LANDMARKS]
    source = np.float64([point for _, point in LANDMARKS])
    affine_points, _ = map_points(as_homogeneous(affine), source)
    projected, _ = map_points(homography, source)
    translation = np.array(((1.0, 0.0, -CROP_X), (0.0, 1.0, -CROP_Y), (0.0, 0.0, 1.0)))
    scale = np.diag((SCALE, SCALE, 1.0))
    composed = scale @ translation @ homography
    final_points, _ = map_points(composed, source)
    rows = []
    for index, name in enumerate(names):
        in_crop = (CROP_X <= projected[index, 0] < CROP_X + CROP_W and
                   CROP_Y <= projected[index, 1] < CROP_Y + CROP_H)
        sequential = (projected[index] - np.array((CROP_X, CROP_Y))) * SCALE
        error = float(np.linalg.norm(sequential - final_points[index]))
        rows.append({
            "punto": name,
            "x_origen": f"{source[index, 0]:.6f}", "y_origen": f"{source[index, 1]:.6f}",
            "x_afin": f"{affine_points[index, 0]:.6f}", "y_afin": f"{affine_points[index, 1]:.6f}",
            "x_proyectiva": f"{projected[index, 0]:.6f}", "y_proyectiva": f"{projected[index, 1]:.6f}",
            "visible_recorte": "1" if in_crop else "0",
            "x_recorte_escala": f"{final_points[index, 0]:.6f}",
            "y_recorte_escala": f"{final_points[index, 1]:.6f}",
            "error_composicion_px": f"{error:.12f}",
        })
    return rows


def run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = make_scene()
    src_affine = SRC_CORNERS[[0, 1, 3]]
    affine = cv2.getAffineTransform(src_affine, AFFINE_DST)
    homography = cv2.getPerspectiveTransform(SRC_CORNERS, PERSPECTIVE_DST)
    source_points = np.float64([point for _, point in LANDMARKS])
    labels = [name for name, _ in LANDMARKS]

    transformation_figure(scene, affine, homography, source_points, labels,
                          output_dir / "1_Transformaciones_Coordenadas.png")
    interpolation_figure(scene, homography, output_dir / "1_Interpolacion_Y_Remuestreo.png")
    rows = make_rows(affine, homography)
    write_csv(rows, output_dir / "1_mapeo_coordenadas.csv")

    print(f"Matriz afin (2x3):\n{affine}")
    print(f"Homografia (3x3):\n{homography}")
    print(f"Orden de composicion: escala x{SCALE} @ traslacion de recorte @ homografia")
    print(f"Error maximo de composicion de puntos: {max(float(r['error_composicion_px']) for r in rows):.3e} px")
    print(f"Filas de puntos: {len(rows)}; figuras y CSV: {output_dir}")


def main() -> None:
    project_dir = Path(__file__).resolve().parents[2]
    default_output = (project_dir / "assets" / "09_transformaciones_geometricas"
                      if (project_dir / "assets").is_dir()
                      else project_dir / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
