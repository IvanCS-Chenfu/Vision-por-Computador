#!/usr/bin/env python3
"""Ilustra supuestos y ambigüedades del flujo óptico; no estima flujo."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 640, 360
SCRIPT = Path(__file__).resolve()
if SCRIPT.parent.name == "python" and SCRIPT.parent.parent.name == "17_flujo_optico":
    HERE = SCRIPT.parents[2] / "assets" / "17_flujo_optico"
else:
    HERE = SCRIPT.parents[2] / "Figuras" / "7_Movimiento_En_Secuencias_2D"


def textured() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH), 226, np.uint8)
    for y in range(24, HEIGHT, 48):
        for x in range(24, WIDTH, 48):
            code = (x // 48 + 3 * (y // 48)) % 8
            cv2.circle(image, (x, y), 5 + code % 5, 25 + code * 27, -1)
            cv2.line(image, (x - 10, y + 12), (x + 12, y - 10), 18 if code % 2 else 248, 2)
            cv2.rectangle(image, (x + 5, y + 5), (x + 12, y + 12), 245 if code % 2 else 30, -1)
    return image


def arrow(image, start, end, color=(30, 30, 240), scale=1):
    a = (int(start[0]), int(start[1]))
    b = (int(end[0]), int(end[1]))
    cv2.arrowedLine(image, a, b, color, 2, cv2.LINE_AA, tipLength=0.28)


def labeled(image, title: str, subtitle: str) -> np.ndarray:
    panel = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(panel, (0, 0), (WIDTH, 46), (250, 250, 250), -1)
    cv2.putText(panel, title, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(panel, subtitle, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, .38, (50, 50, 50), 1, cv2.LINE_AA)
    return panel


def make_panels() -> list[np.ndarray]:
    base = textured()
    p1 = labeled(base.copy(), "Traslacion aparente", "Textura visible con brillo constante; flechas: desplazamiento esquematico")
    for y in range(90, 330, 60):
        for x in range(70, 590, 100):
            arrow(p1, (x, y), (x + 25, y))

    expansion = base.copy()
    center = (WIDTH // 2, HEIGHT // 2)
    p2 = labeled(expansion, "Expansion radial", "El campo depende de la posicion; no equivale por si solo a velocidad 3D")
    for y in (95, 180, 265):
        for x in (100, 220, 420, 540):
            dx, dy = x - center[0], y - center[1]
            arrow(p2, (x, y), (x + dx * .09, y + dy * .09))
    cv2.drawMarker(p2, center, (20, 150, 20), cv2.MARKER_CROSS, 18, 2)

    obj0, obj1 = base.copy(), base.copy()
    cv2.rectangle(obj0, (205, 115), (365, 250), 90, -1)
    cv2.circle(obj0, (250, 165), 24, 245, -1)
    cv2.line(obj0, (290, 145), (340, 220), 15, 5)
    cv2.rectangle(obj1, (242, 115), (402, 250), 90, -1)
    cv2.circle(obj1, (287, 165), 24, 245, -1)
    cv2.line(obj1, (327, 145), (377, 220), 15, 5)
    p3 = labeled(obj0, "Objeto movil y oclusion", "El contorno tapa textura; los puntos pueden perderse entre cuadros")
    arrow(p3, (260, 275), (300, 275))

    flat = np.full((HEIGHT, WIDTH), 150, np.uint8)
    p4 = labeled(flat, "Region sin textura", "Sin gradientes locales no hay senal para restringir el desplazamiento")
    cv2.rectangle(p4, (120, 110), (520, 285), (110, 110, 110), 3)
    cv2.putText(p4, "muchos desplazamientos compatibles", (132, 205), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (25, 25, 25), 1, cv2.LINE_AA)

    edge = np.zeros((HEIGHT, WIDTH), np.uint8)
    edge[:, WIDTH // 2:] = 220
    p5 = labeled(edge, "Problema de apertura", "Borde vertical: u (normal) se restringe; v (paralelo) es ambiguo")
    cv2.rectangle(p5, (280, 150), (360, 215), (40, 100, 20), 2)
    arrow(p5, (320, 180), (320, 145), (220, 50, 20))
    arrow(p5, (320, 180), (365, 180), (30, 30, 240))
    cv2.putText(p5, "v ambiguo", (365, 168), cv2.FONT_HERSHEY_SIMPLEX, .42, (150, 20, 10), 1, cv2.LINE_AA)
    cv2.putText(p5, "u observable", (350, 205), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 180), 1, cv2.LINE_AA)

    bright0 = base.copy()
    bright1 = cv2.convertScaleAbs(base, alpha=1.0, beta=35)
    p6 = labeled(np.full((HEIGHT, WIDTH), 220, np.uint8), "Cambio global de iluminacion",
                 "La escena estatica cambia de intensidad: falla la constancia de brillo")
    small0 = cv2.resize(bright0, (300, 260), interpolation=cv2.INTER_AREA)
    small1 = cv2.resize(bright1, (300, 260), interpolation=cv2.INTER_AREA)
    p6[75:335, 10:310] = cv2.cvtColor(small0, cv2.COLOR_GRAY2BGR)
    p6[75:335, 330:630] = cv2.cvtColor(small1, cv2.COLOR_GRAY2BGR)
    cv2.putText(p6, "t", (145, 355), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
    cv2.putText(p6, "t + dt", (445, 355), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
    return [p1, p2, p3, p4, p5, p6]


def write_metrics(path: Path) -> None:
    rows = [
        ["traslacion_texturada", 12, 0, "alta", "si", "caso ideal de brillo constante"],
        ["expansion_radial", "variable", "variable", "alta", "si", "campo dependiente de la posición"],
        ["objeto_y_occlusion", "por regiones", "por regiones", "parcial", "no", "movimiento relativo y zonas sin correspondencia"],
        ["region_sin_textura", "indeterminado", "indeterminado", "nula", "si", "sin gradiente no hay restricción local"],
        ["borde_vertical_apertura", "observable", "ambiguo", "unidimensional", "si", "se observa la componente normal al borde"],
        ["cambio_iluminacion", 0, 0, "alta", "no", "la intensidad cambia aunque no haya movimiento"],
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["escenario", "u_px", "v_px", "textura_informativa", "constancia_brillo", "lectura"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panels = make_panels()
    # 3 columnas x 2 filas, con marco para separar visualmente los casos.
    panels = [cv2.copyMakeBorder(p, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(200, 200, 200)) for p in panels]
    top = cv2.hconcat(panels[:3])
    bottom = cv2.hconcat(panels[3:])
    figure = cv2.vconcat((top, bottom))
    target = args.output_dir / "1_Escenarios_Flujo_Optico.png"
    if not cv2.imwrite(str(target), figure):
        raise RuntimeError(f"No se pudo escribir {target}")
    write_metrics(args.output_dir / "1_escenarios.csv")
    print(f"Figura: {target}")
    print(f"CSV: {args.output_dir / '1_escenarios.csv'}")


if __name__ == "__main__":
    main()
