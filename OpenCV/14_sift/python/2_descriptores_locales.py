#!/usr/bin/env python3
"""Compara SIFT y ORB sobre los mismos keypoints conocidos bajo cambios controlados."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 720, 480
CENTERS = [(220, 165), (360, 165), (500, 165), (220, 315), (360, 315), (500, 315)]
TILE_NAMES = ["rejilla", "anillos", "diagonales", "cruces", "arcos", "mixta"]
CONDITIONS = ["base", "rotacion_30", "escala_1_25", "brillo_contraste", "desenfoque"]
METHODS = ("SIFT", "ORB")


def make_scene() -> np.ndarray:
    """Escena sintética determinista con seis patrones texturales locales."""
    image = np.full((HEIGHT, WIDTH), 226, np.uint8)
    for i, (cx, cy) in enumerate(CENTERS):
        tile = np.full((121, 121), 35 + 17 * i, np.uint8)
        tx = ty = 60
        if i == 0:
            for y in range(6, 116, 12):
                for x in range(6, 116, 12):
                    if ((x - 6) // 12 + (y - 6) // 12) % 2 == 0:
                        cv2.rectangle(tile, (x, y), (x + 5, y + 5), 245, -1)
        elif i == 1:
            for radius in (9, 17, 26, 35, 44):
                cv2.circle(tile, (tx, ty), radius, 245 if radius % 2 else 105, 3)
            cv2.line(tile, (tx - 52, ty), (tx + 52, ty), 210, 2)
        elif i == 2:
            for offset in range(-54, 60, 14):
                cv2.line(tile, (tx - 54, ty + offset), (tx + 54, ty + offset - 32), 235, 3)
                cv2.line(tile, (tx - 54, ty + offset), (tx + 54, ty + offset + 32), 100, 2)
        elif i == 3:
            for offset in (-40, -20, 0, 20, 40):
                cv2.line(tile, (tx + offset, 6), (tx + offset, ty + 54), 235, 3)
                cv2.line(tile, (6, ty + offset), (tx + 54, ty + offset), 110, 3)
            cv2.circle(tile, (tx, ty), 16, 245, 2)
        elif i == 4:
            for radius in (8, 16, 24, 33, 43):
                cv2.ellipse(tile, (tx, ty), (radius, max(5, radius // 2)), 25, 0, 300, 235, 3)
            cv2.line(tile, (tx - 48, ty + 38), (tx + 48, ty - 32), 110, 3)
        else:
            for k in range(10):
                px = 15 + ((k * 31 + 13) % 90)
                py = 15 + ((k * 37 + 29) % 90)
                radius = 4 + (k * 5) % 11
                cv2.circle(tile, (px, py), radius, 245 if k % 2 else 105, 2 + k % 2)
                cv2.line(tile, (px - radius, py + radius), (px + radius, py - radius), 225, 2)
        x0, y0 = cx - 60, cy - 60
        image[y0:y0 + 121, x0:x0 + 121] = tile
        cv2.rectangle(image, (x0, y0), (cx + 60, cy + 60), 245, 2)
    return image


def transform_scene(image: np.ndarray, condition: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Devuelve imagen, matriz afín, escala local y cambio angular del contenido."""
    center = (WIDTH / 2.0, HEIGHT / 2.0)
    if condition == "base":
        matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64)
        return image.copy(), matrix, 1.0, 0.0
    if condition == "rotacion_30":
        matrix = cv2.getRotationMatrix2D(center, 30.0, 1.0)
        return cv2.warpAffine(image, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=226), matrix, 1.0, -30.0
    if condition == "escala_1_25":
        matrix = cv2.getRotationMatrix2D(center, 0.0, 1.25)
        return cv2.warpAffine(image, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=226), matrix, 1.25, 0.0
    if condition == "brillo_contraste":
        return cv2.convertScaleAbs(image, alpha=0.72, beta=38), np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64), 1.0, 0.0
    if condition == "desenfoque":
        return cv2.GaussianBlur(image, (0, 0), 1.4), np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64), 1.0, 0.0
    raise ValueError(f"Condición desconocida: {condition}")


def transformed_keypoints(matrix: np.ndarray, scale: float, angle_delta: float) -> list[cv2.KeyPoint]:
    points = []
    for x, y in CENTERS:
        mapped = matrix @ np.array([x, y, 1.0], np.float64)
        # La matriz de OpenCV opera en coordenadas de imagen (y hacia abajo).
        points.append(cv2.KeyPoint(float(mapped[0]), float(mapped[1]), 31.0 * scale,
                                   float(angle_delta % 360.0), 1.0, 0, -1))
    return points


def extract(method: str, image: np.ndarray, keypoints: list[cv2.KeyPoint]):
    extractor = cv2.SIFT_create() if method == "SIFT" else cv2.ORB_create(nfeatures=1000, WTA_K=2)
    points, descriptors = extractor.compute(image, list(keypoints))
    if descriptors is None:
        return points, None
    return points, descriptors


def descriptor_rows(scene: np.ndarray):
    raw: dict[tuple[str, str], list[float]] = {}
    metadata: dict[str, tuple[int, str, str]] = {}
    for condition in CONDITIONS:
        image, matrix, scale, angle_delta = transform_scene(scene, condition)
        source_points = transformed_keypoints(matrix, scale, angle_delta)
        for method in METHODS:
            points, descriptors = extract(method, image, source_points)
            if descriptors is None or len(points) != len(CENTERS):
                raise RuntimeError(f"{method} devolvió {0 if descriptors is None else len(points)} de {len(CENTERS)} descriptores en {condition}")
            if condition == "base":
                metadata[method] = (descriptors.shape[1], str(descriptors.dtype), "L2" if method == "SIFT" else "Hamming")
            base_image, base_matrix, base_scale, base_angle = transform_scene(scene, "base")
            _, base_descriptors = extract(method, base_image, transformed_keypoints(base_matrix, base_scale, base_angle))
            assert base_descriptors is not None
            distances = []
            for i, (a, b) in enumerate(zip(base_descriptors, descriptors)):
                norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
                distances.append(float(cv2.norm(a, b, norm)))
                raw.setdefault((method, condition), []).append(distances[-1])
    rows = []
    for method in METHODS:
        width, dtype, metric = metadata[method]
        for condition in CONDITIONS:
            values = raw[(method, condition)]
            rows.append({"descriptor": method, "transformacion": condition, "puntos_comunes": len(values),
                         "dimension": width, "tipo": dtype, "distancia": metric,
                         "distancia_mediana": float(np.median(values)),
                         "distancia_media": float(np.mean(values)),
                         "distancia_min": float(np.min(values)), "distancia_max": float(np.max(values))})
    return rows, raw, metadata


def save_scene(scene: np.ndarray, path: Path) -> None:
    canvas = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    for i, ((x, y), name) in enumerate(zip(CENTERS, TILE_NAMES)):
        color = (30, 180, 90)
        cv2.circle(canvas, (x, y), 20, color, 2, cv2.LINE_AA)
        cv2.arrowedLine(canvas, (x, y), (x + 18, y - 10), (40, 100, 220), 2, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(canvas, f"P{i + 1} {name}", (x - 86, y + 72), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (245, 245, 245), 3, cv2.LINE_AA)
        cv2.putText(canvas, f"P{i + 1} {name}", (x - 86, y + 72), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (30, 30, 30), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def render_distance_plot(rows: list[dict], path: Path) -> None:
    canvas = np.full((620, 1160, 3), (248, 249, 251), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Distancia del descriptor al mismo punto de referencia", (34, 43), font, 0.8,
                (35, 48, 62), 2, cv2.LINE_AA)
    colors = [(92, 130, 205), (203, 111, 58), (95, 159, 108), (170, 116, 178), (115, 128, 138)]
    panels = [("SIFT - distancia L2 (unidades del descriptor)", "SIFT"),
              ("ORB - distancia Hamming (bits distintos, de 0 a 256)", "ORB")]
    for panel_index, (title, method) in enumerate(panels):
        left, top, width, height = 72, 96 + panel_index * 255, 1040, 184
        cv2.putText(canvas, title, (left, top - 13), font, 0.56, (40, 50, 60), 1, cv2.LINE_AA)
        baseline = top + height
        cv2.line(canvas, (left, baseline), (left + width, baseline), (100, 110, 120), 1)
        subset = [r for r in rows if r["descriptor"] == method]
        max_val = max(float(r["distancia_max"]) for r in subset) * 1.18 or 1.0
        bar_width, gap = 112, 78
        for i, row in enumerate(subset):
            x = left + 36 + i * (bar_width + gap)
            med, low, high = (float(row[k]) for k in ("distancia_mediana", "distancia_min", "distancia_max"))
            med_h = int(med / max_val * (height - 20))
            low_y, high_y = baseline - int(low / max_val * (height - 20)), baseline - int(high / max_val * (height - 20))
            cv2.rectangle(canvas, (x, baseline - med_h), (x + bar_width, baseline), colors[i], -1)
            cx = x + bar_width // 2
            cv2.line(canvas, (cx, high_y), (cx, low_y), (45, 50, 60), 2)
            cv2.line(canvas, (cx - 7, high_y), (cx + 7, high_y), (45, 50, 60), 2)
            cv2.line(canvas, (cx - 7, low_y), (cx + 7, low_y), (45, 50, 60), 2)
            cv2.putText(canvas, f"{med:.1f}", (x + 16, baseline - med_h - 8), font, 0.43,
                        (45, 50, 60), 1, cv2.LINE_AA)
            cv2.putText(canvas, CONDITIONS[i].replace("_", " "), (x - 8, baseline + 21), font, 0.35,
                        (45, 50, 60), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Barra: mediana de 6 puntos; rango: minimo a maximo. Cada descriptor tiene escala propia.",
                (34, 603), font, 0.43, (60, 70, 80), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def render_diagram(path: Path) -> None:
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 520" role="img" aria-labelledby="t d">
<title id="t">Del keypoint a un descriptor SIFT u ORB</title>
<desc id="d">Un keypoint define posición, escala y orientación. SIFT resume orientaciones de gradiente en una cuadrícula; BRIEF compara intensidades en pares y ORB orienta el patrón binario.</desc>
<defs><style>text{font-family:DejaVu Sans,sans-serif;fill:#25384b}.title{font-size:27px;font-weight:700}.head{font-size:21px;font-weight:700}.body{font-size:16px}.small{font-size:14px;fill:#617286}.box{fill:#fff;stroke:#d2dce6;stroke-width:2}.grid{stroke:#70869b;stroke-width:1.5}.ray{stroke:#326b92;stroke-width:3}.dot{fill:#d86448}.pair{stroke:#a1529a;stroke-width:2.5}</style></defs>
<rect width="1120" height="520" fill="#f2f5f8"/><text x="34" y="46" class="title">Un descriptor representa el entorno en el marco del keypoint</text>
<g transform="translate(30 78)"><rect width="300" height="390" rx="16" class="box"/><text x="22" y="42" class="head">1 · Keypoint</text><circle cx="150" cy="208" r="93" fill="#e4edf3" stroke="#326b92" stroke-width="3"/><circle cx="150" cy="208" r="55" fill="none" stroke="#83a9bf" stroke-dasharray="5 5" stroke-width="2"/><circle cx="150" cy="208" r="7" fill="#d86448"/><line x1="150" y1="208" x2="220" y2="160" class="ray"/><polygon points="220,160 205,162 214,175" fill="#326b92"/><text x="112" y="330" class="body">posición · escala · orientación</text><text x="35" y="362" class="small">La localización puede proceder de otro detector.</text></g>
<g transform="translate(365 78)"><rect width="350" height="390" rx="16" class="box"/><text x="22" y="42" class="head">2 · SIFT: gradientes</text><text x="34" y="82" class="small">Patrón esquemático: 4 × 4 celdas, 8 direcciones</text><rect x="55" y="112" width="240" height="192" fill="#e8f0f5" stroke="#70869b" stroke-width="2"/><path d="M115 112v192 M175 112v192 M235 112v192 M55 160h240 M55 208h240 M55 256h240" class="grid"/><g stroke="#326b92" stroke-width="3"><path d="M76 145l22-12 M137 143l16-18 M197 143l-17-12 M255 145l16-2 M76 187l12 15 M137 189l19 2 M197 190l10 15 M255 188l-15 17 M76 236l20-9 M137 235l-15-16 M197 237l19-2 M255 235l-16 13 M76 282l15-14 M137 282l19 5 M197 280l-16-13 M255 282l18-7"/></g><text x="36" y="342" class="body">histogramas de orientación locales</text><text x="36" y="369" class="small">vector flotante · normalmente distancia L2</text></g>
<g transform="translate(750 78)"><rect width="340" height="390" rx="16" class="box"/><text x="22" y="42" class="head">3 · BRIEF / ORB: bits</text><text x="28" y="82" class="small">Comparaciones de intensidad en pares</text><rect x="45" y="112" width="250" height="192" fill="#e8f0f5" stroke="#70869b" stroke-width="2"/><path d="M107 112v192 M170 112v192 M232 112v192 M45 160h250 M45 208h250 M45 256h250" class="grid"/><g><circle cx="91" cy="143" r="6" class="dot"/><circle cx="202" cy="179" r="6" class="dot"/><line x1="91" y1="143" x2="202" y2="179" class="pair"/><circle cx="252" cy="236" r="6" class="dot"/><circle cx="133" cy="277" r="6" class="dot"/><line x1="252" y1="236" x2="133" y2="277" class="pair"/><circle cx="151" cy="135" r="6" class="dot"/><circle cx="83" cy="221" r="6" class="dot"/><line x1="151" y1="135" x2="83" y2="221" class="pair"/></g><text x="35" y="342" class="body">secuencia compacta de pruebas binarias</text><text x="35" y="369" class="small">ORB orienta el patrón · Hamming con WTA_K=2</text></g>
<text x="35" y="500" class="small">La figura es conceptual: el extractor real usa más muestras y detalles de implementación.</text></svg>'''
    path.write_text(svg, encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = make_scene()
    rows, _, metadata = descriptor_rows(scene)
    scene_path = output_dir / "2_Escena_Descriptores.png"
    if not cv2.imwrite(str(scene_path), scene):
        raise OSError(f"No se pudo guardar {scene_path}")
    save_scene(scene, output_dir / "2_Keypoints_Y_Regiones.png")
    render_distance_plot(rows, output_dir / "2_Distancia_Bajo_Transformaciones.png")
    render_diagram(output_dir / "2_Keypoint_Region_Descriptor.svg")
    write_csv(output_dir / "2_metricas_descriptores.csv", rows)
    print(f"OpenCV {cv2.__version__}; resultados: {output_dir}")
    for method in METHODS:
        dimension, dtype, metric = metadata[method]
        values = [r["distancia_mediana"] for r in rows if r["descriptor"] == method]
        print(f"{method}: descriptor {dimension}D {dtype}, {metric}; medianas={values}")


def default_output_dir() -> Path:
    script = Path(__file__).resolve()
    repo = script.parents[2]
    public = repo / "assets" / "14_sift"
    if public.is_dir():
        return public
    return script.parents[2] / "Figuras" / "6_Caracteristicas_Locales_Y_Correspondencias"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
