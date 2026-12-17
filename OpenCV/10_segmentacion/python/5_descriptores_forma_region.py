#!/usr/bin/env python3
"""Compara representaciones y descriptores de máscaras bajo transformaciones."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
BACKGROUND = (29, 36, 45)
FOREGROUND = (226, 232, 236)


def make_shapes() -> dict[str, np.ndarray]:
    """Formas binarias con geometrías distintas y una cavidad conocida."""
    concave = np.zeros((256, 256), dtype=np.uint8)
    polygon = np.array(((55, 50), (198, 50), (198, 82), (104, 82),
                        (104, 116), (174, 116), (174, 148), (104, 148),
                        (104, 202), (55, 202)), dtype=np.int32)
    cv2.fillPoly(concave, [polygon], 255)
    cv2.circle(concave, (76, 105), 7, 0, -1)

    triangle = np.zeros_like(concave)
    cv2.fillPoly(triangle, [np.array(((55, 196), (128, 48), (202, 196)), dtype=np.int32)], 255)
    cv2.rectangle(triangle, (118, 148), (138, 196), 0, -1)

    ellipse = np.zeros_like(concave)
    cv2.ellipse(ellipse, (128, 128), (74, 48), 25, 0, 360, 255, -1)
    return {"concava": concave, "triangular": triangle, "eliptica": ellipse}


def transform_masks(mask: np.ndarray) -> dict[str, np.ndarray]:
    center = (mask.shape[1] / 2.0, mask.shape[0] / 2.0)
    translate = np.float32(((1, 0, 24), (0, 1, -17)))
    rotate = cv2.getRotationMatrix2D(center, 27.0, 1.0)
    scale = cv2.getRotationMatrix2D(center, 0.0, 1.35)
    shifted = cv2.warpAffine(mask, translate, (mask.shape[1], mask.shape[0]),
                             flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rotated = cv2.warpAffine(mask, rotate, (mask.shape[1], mask.shape[0]),
                             flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    enlarged = cv2.warpAffine(mask, scale, (mask.shape[1], mask.shape[0]),
                              flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    small = cv2.resize(mask, (mask.shape[1] // 2, mask.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
    low_resolution = cv2.resize(small, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    perturbed = mask.copy()
    for point in ((202, 154), (203, 154), (202, 155), (90, 45), (91, 45)):
        cv2.circle(perturbed, point, 1, 255, -1)
    for point in ((55, 106), (56, 106), (57, 106), (75, 98)):
        cv2.circle(perturbed, point, 1, 0, -1)
    return {
        "original": mask.copy(), "traslacion": shifted, "rotacion_27_grados": rotated,
        "escala_1_35": enlarged, "resolucion_mitad": low_resolution, "perturbacion_borde": perturbed,
    }


def hole_count(hierarchy: np.ndarray | None) -> int:
    if hierarchy is None:
        return 0
    hierarchy = hierarchy.reshape(-1, 4)
    count = 0
    for index in range(len(hierarchy)):
        depth, parent = 0, int(hierarchy[index][3])
        while parent != -1:
            depth += 1
            parent = int(hierarchy[parent][3])
        count += depth % 2
    return count


def measure(shape_name: str, transform_name: str, mask: np.ndarray) -> dict[str, str | int]:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    moments = cv2.moments(binary, binaryImage=True)
    contours, hierarchy = cv2.findContours(binary.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    area = int(cv2.countNonZero(binary))
    if moments["m00"]:
        centroid_x = moments["m10"] / moments["m00"]
        centroid_y = moments["m01"] / moments["m00"]
    else:
        centroid_x = centroid_y = 0.0
    x, y, width, height = cv2.boundingRect(binary)
    component_labels, _ = cv2.connectedComponents(binary, connectivity=8)
    compactness = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0
    hu = cv2.HuMoments(moments).reshape(-1)
    result: dict[str, str | int] = {
        "forma": shape_name, "transformacion": transform_name,
        "area_pixeles": area, "perimetro_px": f"{perimeter:.6f}",
        "centroide_x": f"{centroid_x:.6f}", "centroide_y": f"{centroid_y:.6f}",
        "aspecto_caja": f"{width / height:.6f}" if height else "0",
        "compacidad": f"{compactness:.8f}",
        "componentes_8": component_labels - 1, "huecos": hole_count(hierarchy),
    }
    for index, value in enumerate(hu, start=1):
        signed_log = -math.copysign(math.log10(max(abs(float(value)), 1e-30)), float(value)) if value else 0.0
        result[f"hu{index}_log"] = f"{signed_log:.8f}"
    return result


def thin_zhang_suen(mask: np.ndarray) -> np.ndarray:
    """Adelgazamiento Zhang-Suen: dos subiteraciones hasta estabilizar la máscara."""
    image = (mask > 0).astype(np.uint8)
    while True:
        removed_any = False
        for phase in (0, 1):
            p2 = image[:-2, 1:-1]
            p3 = image[:-2, 2:]
            p4 = image[1:-1, 2:]
            p5 = image[2:, 2:]
            p6 = image[2:, 1:-1]
            p7 = image[2:, :-2]
            p8 = image[1:-1, :-2]
            p9 = image[:-2, :-2]
            neighbors = (p2, p3, p4, p5, p6, p7, p8, p9)
            count = sum(neighbor for neighbor in neighbors)
            sequence = (*neighbors, p2)
            transitions = sum((first == 0) & (second == 1)
                              for first, second in zip(sequence, sequence[1:]))
            condition = (image[1:-1, 1:-1] == 1) & (count >= 2) & (count <= 6) & (transitions == 1)
            if phase == 0:
                condition &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                condition &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if np.any(condition):
                image[1:-1, 1:-1][condition] = 0
                removed_any = True
        if not removed_any:
            break
    return image * 255


def panel(title: str, image: np.ndarray, size: tuple[int, int] = (300, 235)) -> np.ndarray:
    width, height = size
    shown = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    factor = min((width - 20) / shown.shape[1], (height - 52) / shown.shape[0])
    resized = cv2.resize(shown, (max(1, round(shown.shape[1] * factor)),
                                 max(1, round(shown.shape[0] * factor))), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    cv2.putText(canvas, title, (10, 25), FONT, 0.48, (240, 244, 247), 1, cv2.LINE_AA)
    x, y = (width - resized.shape[1]) // 2, 39 + (height - 43 - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def representation_figure(mask: np.ndarray, path: Path) -> None:
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    external = max(contours, key=cv2.contourArea)
    moments = cv2.moments(mask, binaryImage=True)
    centroid = (round(moments["m10"] / moments["m00"]), round(moments["m01"] / moments["m00"]))
    approximation = cv2.approxPolyDP(external, 0.018 * cv2.arcLength(external, True), True)
    x, y, width, height = cv2.boundingRect(mask)

    contour_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_view, contours, -1, (60, 210, 235), 2)
    approx_view = cv2.cvtColor(np.zeros_like(mask), cv2.COLOR_GRAY2BGR)
    cv2.polylines(approx_view, [approximation], True, (75, 210, 130), 2)
    box_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(box_view, (x, y), (x + width - 1, y + height - 1), (70, 190, 245), 2)
    cv2.drawMarker(box_view, centroid, (40, 60, 250), cv2.MARKER_CROSS, 15, 2)

    skeleton_view = thin_zhang_suen(mask)
    radial = np.zeros((256, 360, 3), dtype=np.uint8)
    center = np.array(centroid, dtype=np.float64)
    vectors = external[:, 0, :].astype(np.float64) - center
    angles = (np.arctan2(-vectors[:, 1], vectors[:, 0]) + 2 * np.pi) % (2 * np.pi)
    radii = np.linalg.norm(vectors, axis=1)
    bins = np.zeros(360, dtype=np.float64)
    for angle, radius in zip(angles, radii):
        index = int(round(angle * 180 / np.pi)) % 360
        bins[index] = max(bins[index], radius)
    observed = np.where(bins > 0)[0]
    if observed.size:
        for first, second in zip(observed, np.roll(observed, -1)):
            if (second - first) % 360 == 1:
                cv2.line(radial, (first, 235 - round(bins[first])),
                         (second, 235 - round(bins[second])), (80, 205, 250), 2)
    cv2.line(radial, (0, 235), (359, 235), (150, 160, 170), 1)
    cv2.putText(radial, "angulo", (145, 252), FONT, 0.42, (235, 238, 241), 1, cv2.LINE_AA)
    cv2.putText(radial, "distancia", (5, 18), FONT, 0.40, (235, 238, 241), 1, cv2.LINE_AA)

    tiles = [
        panel("Mascara binaria", mask), panel("Contorno exterior e interior", contour_view),
        panel("Aproximacion poligonal", approx_view), panel("Caja y centroide", box_view),
        panel("Adelgazamiento Zhang-Suen", skeleton_view), panel("Firma radial respecto al centroide", radial),
    ]
    if not cv2.imwrite(str(path), np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:])))):
        raise OSError(f"No se pudo guardar {path}")


def transformation_figure(variants: dict[str, np.ndarray], path: Path) -> None:
    labels = {
        "original": "Original", "traslacion": "Traslacion (+24, -17)",
        "rotacion_27_grados": "Rotacion 27 grados", "escala_1_35": "Escala x1.35",
        "resolucion_mitad": "Resolucion reducida a la mitad", "perturbacion_borde": "Borde perturbado",
    }
    tiles = [panel(labels[name], image) for name, image in variants.items()]
    if not cv2.imwrite(str(path), np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:])))):
        raise OSError(f"No se pudo guardar {path}")


def write_metrics(rows: list[dict[str, str | int]], path: Path) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shapes = make_shapes()
    rows: list[dict[str, str | int]] = []
    for name, mask in shapes.items():
        for transform, variant in transform_masks(mask).items():
            rows.append(measure(name, transform, variant))
    write_metrics(rows, output_dir / "5_metricas_descriptores.csv")
    representation_figure(shapes["concava"], output_dir / "5_Representaciones_Y_Descriptores.png")
    transformation_figure(transform_masks(shapes["concava"]), output_dir / "5_Transformaciones_Descriptores.png")

    selected = {(row["forma"], row["transformacion"]): row for row in rows}
    for transform in ("original", "traslacion", "rotacion_27_grados", "escala_1_35", "resolucion_mitad", "perturbacion_borde"):
        row = selected[("concava", transform)]
        print(f"concava/{transform}: area={row['area_pixeles']}, perimetro={row['perimetro_px']}, "
              f"compacidad={row['compacidad']}, centroide=({row['centroide_x']}, {row['centroide_y']}), "
              f"aspecto={row['aspecto_caja']}, componentes={row['componentes_8']}, huecos={row['huecos']}, "
              f"Hu1_log={row['hu1_log']}")
    print(f"Filas de metricas: {len(rows)}; recursos guardados en {output_dir}")


def main() -> None:
    project_dir = Path(__file__).resolve().parents[2]
    default_output = (project_dir / "assets" / "10_segmentacion" if (project_dir / "assets").is_dir()
                     else project_dir / "Figuras" / "4_Segmentacion_Y_Descripcion_De_Regiones")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
