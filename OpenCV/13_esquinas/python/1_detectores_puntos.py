#!/usr/bin/env python3
"""Compara Harris, Shi-Tomasi y FAST en una escena sintetica controlada."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

SEED = 6101
CELL_W, CELL_H = 240, 190
SCENE_W, SCENE_H = 3 * CELL_W, 2 * CELL_H + 68
CELL_NAMES = ("plana", "borde_recto", "esquina", "textura", "textura_desenfocada", "ruido")
HARRIS_LEVELS = (0.005, 0.01, 0.02, 0.04)
SHI_LEVELS = (0.005, 0.01, 0.03, 0.08)
FAST_LEVELS = (5, 10, 20, 40)
MIN_DISTANCE = 8.0
MAX_CORNERS = 1000


def make_scene() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    cells = []
    cells.append(np.full((CELL_H, CELL_W), 110, np.uint8))
    edge = np.full((CELL_H, CELL_W), 65, np.uint8)
    edge[:, CELL_W // 2:] = 185
    cells.append(edge)
    corner = np.full((CELL_H, CELL_W), 70, np.uint8)
    cv2.rectangle(corner, (55, 45), (185, 145), 220, -1)
    cells.append(corner)
    checker = np.full((CELL_H, CELL_W), 110, np.uint8)
    square = 22
    for y in range(28, 168, square):
        for x in range(36, 212, square):
            if ((x - 36) // square + (y - 28) // square) % 2:
                cv2.rectangle(checker, (x, y), (x + square - 1, y + square - 1), 220, -1)
    cells.append(checker)
    cells.append(cv2.GaussianBlur(checker, (0, 0), 3.0))
    noisy = np.clip(110 + rng.normal(0.0, 24.0, (CELL_H, CELL_W)), 0, 255).astype(np.uint8)
    cells.append(noisy)

    scene = np.full((SCENE_H, SCENE_W), 245, np.uint8)
    for i, (name, cell) in enumerate(zip(CELL_NAMES, cells)):
        row, col = divmod(i, 3)
        x, y = col * CELL_W, row * (CELL_H + 36) + 32
        scene[y:y + CELL_H, x:x + CELL_W] = cell
        cv2.putText(scene, name, (x + 8, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48, 30, 1, cv2.LINE_AA)
        cv2.rectangle(scene, (x, y), (x + CELL_W - 1, y + CELL_H - 1), 150, 1)
    return scene


def active_mask(shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for i in range(len(CELL_NAMES)):
        row, col = divmod(i, 3)
        x, y = col * CELL_W, row * (CELL_H + 36) + 32
        mask[y + 3:y + CELL_H - 3, x + 3:x + CELL_W - 3] = 255
    return mask


def response_maps(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray_float = np.float32(gray)
    harris = cv2.cornerHarris(gray_float, 3, 3, 0.04)
    shi = cv2.cornerMinEigenVal(gray_float, 3, 3)
    harris[mask == 0] = 0
    shi[mask == 0] = 0
    return harris, shi


def harris_points(response: np.ndarray, quality: float, min_distance: float = MIN_DISTANCE) -> list[tuple[int, int]]:
    positive = np.maximum(response, 0)
    peak = float(positive.max())
    if peak <= 0:
        return []
    local_max = cv2.dilate(positive, np.ones((3, 3), np.uint8))
    ys, xs = np.where((positive >= quality * peak) & (positive >= local_max - 1e-12))
    candidates = sorted(((int(x), int(y), float(positive[y, x])) for y, x in zip(ys, xs)),
                        key=lambda item: (-item[2], item[1], item[0]))
    selected: list[tuple[int, int]] = []
    min_sq = min_distance * min_distance
    for x, y, _ in candidates:
        if all((x - sx) ** 2 + (y - sy) ** 2 >= min_sq for sx, sy in selected):
            selected.append((x, y))
            if len(selected) >= MAX_CORNERS:
                break
    return selected


def detector_points(gray: np.ndarray, harris: np.ndarray, shi: np.ndarray, detector: str,
                    parameter: float, mask: np.ndarray) -> list[tuple[int, int]]:
    if detector == "Harris":
        return harris_points(harris, parameter)
    if detector == "Shi-Tomasi":
        corners = cv2.goodFeaturesToTrack(gray, MAX_CORNERS, parameter, MIN_DISTANCE, mask=mask,
                                           blockSize=3, useHarrisDetector=False)
        if corners is None:
            return []
        return [tuple(np.rint(point).astype(int)) for point in corners.reshape(-1, 2)]
    fast = cv2.FastFeatureDetector_create(int(parameter), True, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    return [(int(keypoint.pt[0]), int(keypoint.pt[1])) for keypoint in fast.detect(gray, mask)]


def occupancy(points: list[tuple[int, int]], shape: tuple[int, int]) -> tuple[int, list[int]]:
    height, width = shape
    occupied = set()
    regions = [0] * len(CELL_NAMES)
    for x, y in points:
        occupied.add((min(3, x * 4 // width), min(3, y * 4 // height)))
        col = min(2, max(0, x // CELL_W))
        row = min(1, max(0, y // (CELL_H + 36)))
        regions[row * 3 + col] += 1
    return len(occupied), regions


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["detector", "parametro", "puntos", "celdas_4x4_ocupadas", *[f"region_{n}" for n in CELL_NAMES]]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def color_response(response: np.ndarray) -> np.ndarray:
    positive = np.maximum(response, 0)
    normalized = cv2.normalize(positive, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)


def render_comparison(path: Path, scene: np.ndarray, harris: np.ndarray, shi: np.ndarray,
                      locations: dict[str, list[tuple[int, int]]]) -> None:
    height, width = scene.shape
    scale = min(660 / width, 310 / height)
    out_w, out_h = int(width * scale), int(height * scale)
    canvas = np.full((1280, 1400, 3), (246, 248, 250), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Respuestas y localizaciones de los detectores", (30, 46), font, 0.9, (32, 48, 65), 2, cv2.LINE_AA)
    items = [
        ("Harris: respuesta R", color_response(harris), "Harris", "Mapa de respuesta Harris"),
        ("Shi-Tomasi: min(eigenvalores)", color_response(shi), "Shi-Tomasi", "Mapa del menor autovalor"),
        ("FAST: puntos del test circular", cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR), "FAST",
         "FAST no produce un mapa denso de respuesta"),
    ]
    row_y = (90, 485, 880)
    for (label, response, name, response_caption), y in zip(items, row_y):
        cv2.putText(canvas, label, (30, y), font, 0.58, (40, 55, 70), 1, cv2.LINE_AA)
        heat = cv2.resize(response, (out_w, out_h), interpolation=cv2.INTER_AREA)
        x_heat = 30
        canvas[y + 24:y + 24 + out_h, x_heat:x_heat + out_w] = heat
        overlay = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
        for x, py in locations[name]:
            cv2.circle(overlay, (x, py), 4, (45, 70, 220), 1, cv2.LINE_AA)
            cv2.circle(overlay, (x, py), 1, (45, 70, 220), -1, cv2.LINE_AA)
        overlay = cv2.resize(overlay, (out_w, out_h), interpolation=cv2.INTER_AREA)
        x_overlay = 715
        canvas[y + 24:y + 24 + out_h, x_overlay:x_overlay + out_w] = overlay
        cv2.putText(canvas, f"{response_caption} ({len(locations[name])} puntos en el ejemplo)",
                    (30, y + 24 + out_h + 24), font, 0.42, (70, 85, 100), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Localizaciones tras seleccion y supresion", (715, y + 24 + out_h + 24),
                    font, 0.42, (70, 85, 100), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def render_sweep(path: Path, rows: list[dict]) -> None:
    canvas = np.full((740, 1450, 3), (246, 248, 250), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Efecto del parametro: cantidad y cobertura", (35, 45), font, 0.82,
                (32, 48, 65), 2, cv2.LINE_AA)
    detectors = ("Harris", "Shi-Tomasi", "FAST")
    colors = ((190, 105, 25), (45, 135, 60), (170, 65, 155))
    chart_x, chart_w, chart_h = 110, 1250, 145
    for panel_index, detector in enumerate(detectors):
        y_top = 95 + panel_index * 190
        cv2.putText(canvas, detector, (35, y_top + 24), font, 0.55, (40, 55, 70), 1, cv2.LINE_AA)
        subset = [row for row in rows if row["detector"] == detector]
        max_count = max(int(row["puntos"]) for row in subset) or 1
        baseline = y_top + chart_h
        cv2.line(canvas, (chart_x, baseline), (chart_x + chart_w, baseline), (120, 132, 145), 1)
        bar_width = 115
        gap = (chart_w - len(subset) * bar_width) // (len(subset) + 1)
        for i, row in enumerate(subset):
            x = chart_x + gap + i * (bar_width + gap)
            count = int(row["puntos"])
            cells = int(row["celdas_4x4_ocupadas"])
            bar_h = int(count / max_count * (chart_h - 30))
            cv2.rectangle(canvas, (x, baseline - bar_h), (x + bar_width, baseline), colors[panel_index], -1)
            cv2.putText(canvas, str(count), (x + 26, baseline - bar_h - 7), font, 0.42,
                        (55, 65, 75), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"p={row['parametro']}", (x - 9, baseline + 22), font, 0.34,
                        (55, 65, 75), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{cells}/16 celdas", (x - 12, baseline + 43), font, 0.31,
                        (80, 90, 100), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Barras: puntos retenidos. Etiqueta: celdas espaciales ocupadas; comparar densidad y cobertura.",
                (35, 715), font, 0.4, (65, 80, 95), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def render_tensor_diagram(path: Path) -> None:
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 390" role="img" aria-labelledby="t d">
<title id="t">Autovalores del tensor de estructura</title>
<desc id="d">Una región plana presenta dos autovalores pequeños; un borde, uno grande y otro pequeño; una esquina, ambos grandes.</desc>
<defs><style>text{font-family:DejaVu Sans,sans-serif;fill:#25384b}.title{font-size:27px;font-weight:700}.head{font-size:20px;font-weight:700}.lab{font-size:15px}.small{font-size:13px;fill:#617286}.box{fill:#fff;stroke:#d2dce6;stroke-width:2}.axis{stroke:#70869b;stroke-width:2}.ell{fill:#6ca4c7;fill-opacity:.38;stroke:#326b92;stroke-width:2}</style></defs>
<rect width="1080" height="390" fill="#f2f5f8"/><text x="34" y="43" class="title">Qué revela la variación de intensidad alrededor de un punto</text>
<g transform="translate(30 72)"><rect width="320" height="270" rx="15" class="box"/><text x="22" y="38" class="head">Región plana</text><line x1="60" y1="222" x2="270" y2="222" class="axis"/><line x1="60" y1="222" x2="60" y2="70" class="axis"/><ellipse cx="66" cy="215" rx="13" ry="10" class="ell"/><text x="242" y="244" class="lab">λ₁</text><text x="37" y="79" class="lab">λ₂</text><text x="78" y="145" class="lab">ambos pequeños</text></g>
<g transform="translate(380 72)"><rect width="320" height="270" rx="15" class="box"/><text x="22" y="38" class="head">Borde</text><line x1="60" y1="222" x2="270" y2="222" class="axis"/><line x1="60" y1="222" x2="60" y2="70" class="axis"/><ellipse cx="157" cy="215" rx="92" ry="12" class="ell"/><text x="242" y="244" class="lab">λ₁</text><text x="37" y="79" class="lab">λ₂</text><text x="83" y="145" class="lab">uno grande, otro pequeño</text></g>
<g transform="translate(730 72)"><rect width="320" height="270" rx="15" class="box"/><text x="22" y="38" class="head">Esquina</text><line x1="60" y1="222" x2="270" y2="222" class="axis"/><line x1="60" y1="222" x2="60" y2="70" class="axis"/><ellipse cx="160" cy="145" rx="86" ry="66" class="ell"/><text x="242" y="244" class="lab">λ₁</text><text x="37" y="79" class="lab">λ₂</text><text x="97" y="145" class="lab">ambos grandes</text></g>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def render_fast_diagram(path: Path) -> None:
    points = [
        (0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
        (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3),
    ]
    cx, cy, unit = 310, 245, 58
    dots = []
    for i, (x, y) in enumerate(points):
        px, py = cx + x * unit, cy + y * unit
        active = 2 <= i <= 10
        fill = "#d97823" if active else "#8ca0b3"
        dots.append(f'<circle cx="{px}" cy="{py}" r="17" fill="{fill}"/><text x="{px}" y="{py+5}" text-anchor="middle" class="num">{i}</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 500" role="img" aria-labelledby="t d">
<title id="t">Test circular de FAST 9/16</title>
<desc id="d">FAST compara intensidades en 16 píxeles alrededor del candidato. Nueve muestras contiguas deben superar el umbral en el mismo sentido.</desc>
<defs><style>text{{font-family:DejaVu Sans,sans-serif;fill:#25384b}}.title{{font-size:27px;font-weight:700}}.label{{font-size:16px}}.small{{font-size:14px;fill:#617286}}.num{{font-size:11px;fill:#fff;font-weight:700}}.center{{fill:#34495e}}</style></defs>
<rect width="920" height="500" fill="#f2f5f8"/><text x="34" y="46" class="title">FAST 9/16: compara un arco de intensidades</text>
<circle cx="{cx}" cy="{cy}" r="{3.05*unit}" fill="none" stroke="#9aabba" stroke-width="2" stroke-dasharray="6 5"/>
{''.join(dots)}
<circle cx="{cx}" cy="{cy}" r="24" class="center"/><text x="{cx}" y="{cy+6}" text-anchor="middle" fill="#fff" style="font-size:16px;font-weight:700">p</text>
<path d="M630 165h220" stroke="#d97823" stroke-width="8" stroke-linecap="round"/><text x="630" y="145" class="label">9 vecinos contiguos candidatos</text>
<text x="630" y="220" class="label">I(q) > I(p) + t</text><text x="630" y="250" class="small">o bien, en el sentido opuesto</text><text x="630" y="278" class="label">I(q) &lt; I(p) − t</text>
<text x="34" y="468" class="small">Los índices siguen el recorrido del círculo. t es el umbral de diferencia de intensidad; la figura esquematiza el test 9/16.</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = make_scene()
    gray = scene
    mask = active_mask(gray.shape)
    harris, shi = response_maps(gray, mask)
    settings = [("Harris", level) for level in HARRIS_LEVELS]
    settings += [("Shi-Tomasi", level) for level in SHI_LEVELS]
    settings += [("FAST", level) for level in FAST_LEVELS]
    rows = []
    for detector, parameter in settings:
        points = detector_points(gray, harris, shi, detector, parameter, mask)
        cells, regions = occupancy(points, gray.shape)
        rows.append({"detector": detector, "parametro": f"{parameter:g}", "puntos": len(points),
                     "celdas_4x4_ocupadas": cells, **{f"region_{name}": count for name, count in zip(CELL_NAMES, regions)}})
    default_points = {
        "Harris": detector_points(gray, harris, shi, "Harris", HARRIS_LEVELS[1], mask),
        "Shi-Tomasi": detector_points(gray, harris, shi, "Shi-Tomasi", SHI_LEVELS[1], mask),
        "FAST": detector_points(gray, harris, shi, "FAST", FAST_LEVELS[1], mask),
    }
    if len(default_points["Harris"]) == 0 or len(default_points["Shi-Tomasi"]) == 0 or len(default_points["FAST"]) == 0:
        raise AssertionError("La escena debe activar los tres detectores con los parametros iniciales")
    write_csv(output_dir / "1_metricas_detectores.csv", rows)
    if not cv2.imwrite(str(output_dir / "1_Escena_Controlada.png"), scene):
        raise OSError("No se pudo guardar la escena sintetica")
    render_comparison(output_dir / "1_Respuestas_Y_Localizaciones.png", scene, harris, shi, default_points)
    render_sweep(output_dir / "1_Parametros_Cantidad_Cobertura.png", rows)
    render_tensor_diagram(output_dir / "1_Tensor_Estructura_Autovalores.svg")
    render_fast_diagram(output_dir / "1_FAST_16_Circulo.svg")
    for detector in ("Harris", "Shi-Tomasi", "FAST"):
        counts = [int(row["puntos"]) for row in rows if row["detector"] == detector]
        print(f"{detector:11s}: puntos por parametros={counts}")
    print(f"Recursos guardados en {output_dir}")


def default_paths() -> Path:
    script = Path(__file__).resolve()
    public_root = script.parents[2]
    public_assets = public_root / "assets" / "13_esquinas"
    if public_assets.is_dir():
        return public_assets
    theme_root = script.parents[2]
    return theme_root / "Figuras" / "6_Caracteristicas_Locales_Y_Correspondencias"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_paths())
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
