#!/usr/bin/env python3
"""Evalua RANSAC y homografias en una escena plana y otra con paralaje."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 720, 480
RATIO_LIMIT = 0.75
RANSAC_THRESHOLD = 4.0
GROUND_TRUTH_TOLERANCE = 6.0
MAX_DRAW = 45


def textured_plane() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH), 226, np.uint8)
    for row in range(6):
        for col in range(8):
            x, y = 8 + col * 88, 8 + row * 77
            code = row * 8 + col
            base = 55 + (code * 37) % 145
            cv2.rectangle(image, (x, y), (x + 74, y + 63), base, -1)
            cv2.rectangle(image, (x, y), (x + 74, y + 63), 28, 2)
            cv2.circle(image, (x + 17 + code % 9, y + 18 + (code * 3) % 9),
                       5 + code % 8, 245 if code % 2 else 20, 2)
            cv2.line(image, (x + 8, y + 49), (x + 18 + (code * 7) % 48, y + 34),
                     238 if code % 3 else 15, 3)
            cv2.rectangle(image, (x + 43, y + 8), (x + 64, y + 25),
                          16 if code % 2 else 248, -1)
            cv2.putText(image, f"{code:02d}", (x + 37, y + 53), cv2.FONT_HERSHEY_SIMPLEX,
                        0.34, 250 if base < 125 else 15, 1, cv2.LINE_AA)
    return image


def perspective_homography(destination: list[tuple[float, float]]) -> np.ndarray:
    source = np.float32([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]])
    return cv2.getPerspectiveTransform(source, np.float32(destination)).astype(np.float64)


def warp(image: np.ndarray, transform: np.ndarray, interpolation: int = cv2.INTER_LINEAR,
         border_value: int = 226) -> np.ndarray:
    return cv2.warpPerspective(image, transform, (WIDTH, HEIGHT), flags=interpolation,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def make_pairs():
    plane = textured_plane()
    planar_h = perspective_homography([(34, 18), (682, 5), (708, 456), (12, 468)])
    planar_b = warp(plane, planar_h)

    background = textured_plane()
    background_h = np.array([[0.985, -0.018, 24.0], [0.012, 0.978, 12.0],
                             [-0.000018, 0.000012, 1.0]], np.float64)
    foreground_h = np.array([[0.972, -0.015, 51.0], [0.018, 0.968, 7.0],
                             [-0.000014, 0.000009, 1.0]], np.float64)
    foreground = np.zeros_like(background)
    foreground_mask = np.zeros_like(background)
    cv2.rectangle(foreground, (226, 151), (488, 341), 72, -1)
    cv2.rectangle(foreground, (226, 151), (488, 341), 248, 4)
    cv2.circle(foreground, (288, 220), 38, 22, 4)
    cv2.circle(foreground, (288, 220), 12, 240, -1)
    cv2.line(foreground, (342, 188), (455, 188), 248, 5)
    cv2.line(foreground, (343, 210), (428, 210), 190, 3)
    cv2.line(foreground, (345, 235), (455, 315), 245, 4)
    cv2.line(foreground, (460, 235), (345, 315), 120, 4)
    cv2.rectangle(foreground, (375, 248), (432, 292), 250, -1)
    cv2.putText(foreground, "NEAR", (243, 325), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, 245, 2, cv2.LINE_AA)
    cv2.rectangle(foreground_mask, (226, 151), (488, 341), 255, -1)

    source_composite = background.copy()
    source_composite[foreground_mask > 0] = foreground[foreground_mask > 0]
    target_background = warp(background, background_h)
    target_foreground = warp(foreground, foreground_h)
    target_mask = warp(foreground_mask, foreground_h, cv2.INTER_NEAREST, 0)
    target_composite = target_background.copy()
    target_composite[target_mask > 127] = target_foreground[target_mask > 127]
    return (("plano", plane, planar_b, planar_h, planar_h, None, None),
            ("paralaje", source_composite, target_composite, background_h,
             background_h, foreground_h, foreground_mask))


def detector(method: str):
    return cv2.SIFT_create(nfeatures=1800) if method == "SIFT" else cv2.ORB_create(
        nfeatures=1800, WTA_K=2, scaleFactor=1.2, nlevels=8)


def projected(point: tuple[float, float], transform: np.ndarray) -> np.ndarray:
    p = transform @ np.array([point[0], point[1], 1.0], np.float64)
    return p[:2] / p[2]


def match_pair(image_a: np.ndarray, image_b: np.ndarray, method: str):
    key_a, desc_a = detector(method).detectAndCompute(image_a, None)
    key_b, desc_b = detector(method).detectAndCompute(image_b, None)
    if desc_a is None or desc_b is None:
        raise RuntimeError(f"{method}: no se pudieron describir ambas imágenes")
    norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
    pairs = cv2.BFMatcher(norm).knnMatch(desc_a, desc_b, k=2)
    matches = [best for pair in pairs if len(pair) == 2
               for best, second in [pair]
               if best.distance < RATIO_LIMIT * second.distance]
    if len(matches) < 4:
        raise RuntimeError(f"{method}: solo {len(matches)} candidatos; hacen falta al menos 4")
    return key_a, key_b, matches


def ground_truth_errors(matches, key_a, key_b, transform_background, transform_foreground,
                        foreground_mask, target_foreground_mask):
    errors = []
    is_foreground = []
    for match in matches:
        source_xy = key_a[match.queryIdx].pt
        ix = int(np.clip(round(source_xy[0]), 0, WIDTH - 1))
        iy = int(np.clip(round(source_xy[1]), 0, HEIGHT - 1))
        foreground = foreground_mask is not None and foreground_mask[iy, ix] > 127
        transform = transform_foreground if foreground else transform_background
        error = float(np.linalg.norm(projected(source_xy, transform) - key_b[match.trainIdx].pt))
        destination = projected(source_xy, transform)
        if not (0 <= destination[0] < WIDTH and 0 <= destination[1] < HEIGHT):
            error = float("inf")
        # Un punto de fondo tapado en B no es visible y no puede tener correspondencia válida.
        if not foreground and target_foreground_mask is not None:
            destination = projected(source_xy, transform_background)
            if 0 <= destination[0] < WIDTH and 0 <= destination[1] < HEIGHT:
                tx = int(np.clip(round(destination[0]), 0, WIDTH - 1))
                ty = int(np.clip(round(destination[1]), 0, HEIGHT - 1))
            else:
                tx = ty = -1
            if tx >= 0 and target_foreground_mask[ty, tx] > 127:
                error = float("inf")
        elif foreground and target_foreground_mask is not None:
            if not (0 <= destination[0] < WIDTH and 0 <= destination[1] < HEIGHT):
                error = float("inf")
            else:
                tx = int(np.clip(round(destination[0]), 0, WIDTH - 1))
                ty = int(np.clip(round(destination[1]), 0, HEIGHT - 1))
                if target_foreground_mask[ty, tx] <= 127:
                    error = float("inf")
        errors.append(error)
        is_foreground.append(foreground)
    return np.asarray(errors), np.asarray(is_foreground, bool)


def coverage(matches, key_a, mask) -> tuple[int, float]:
    cells = set()
    points = []
    for match in matches:
        x, y = key_a[match.queryIdx].pt
        cells.add((min(3, int(4 * x / WIDTH)), min(3, int(4 * y / HEIGHT))))
        points.append([x, y])
    area = 0.0
    if len(points) >= 3:
        hull = cv2.convexHull(np.float32(points))
        area = float(cv2.contourArea(hull) / (WIDTH * HEIGHT))
    return len(cells), area


def evaluate_scenario(name, image_a, image_b, h_true_bg, h_true_fg, foreground_mask,
                      method, threshold):
    key_a, key_b, matches = match_pair(image_a, image_b, method)
    src = np.float32([key_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([key_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    cv2.setRNGSeed(42)
    direct, _ = cv2.findHomography(src, dst, 0)
    estimated, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold,
                                                maxIters=5000, confidence=0.999)
    if estimated is None or inlier_mask is None:
        raise RuntimeError(f"{name}/{method}: RANSAC no pudo estimar una homografía")
    inliers = inlier_mask.ravel().astype(bool)
    expected_foreground = warp(foreground_mask, h_true_fg, cv2.INTER_NEAREST, 0) if foreground_mask is not None else None
    gt_error, source_is_foreground = ground_truth_errors(matches, key_a, key_b, h_true_bg,
                                                          h_true_fg, foreground_mask,
                                                          expected_foreground)
    gt_correct = gt_error <= GROUND_TRUTH_TOLERANCE
    residuals = np.linalg.norm(dst.reshape(-1, 2) - cv2.perspectiveTransform(src, estimated).reshape(-1, 2), axis=1)
    cells, hull_fraction = coverage([m for m, keep in zip(matches, inliers) if keep], key_a, None)
    direct_residual = np.linalg.norm(dst.reshape(-1, 2) - cv2.perspectiveTransform(src, direct).reshape(-1, 2), axis=1) if direct is not None else np.array([])
    row = {
        "escenario": name, "descriptor": method, "umbral_px": threshold,
        "candidatos_ratio": len(matches), "inliers_ransac": int(inliers.sum()),
        "precision_inliers_sobre_verdad_sintetica": float(gt_correct[inliers].mean()) if inliers.any() else 0.0,
        "matches_correctos_en_escena": int(gt_correct.sum()),
        "matches_correctos_rechazados": int(np.count_nonzero(gt_correct & ~inliers)),
        "inliers_en_primer_plano": int(np.count_nonzero(inliers & source_is_foreground)),
        "celdas_cubiertas_4x4": cells, "fraccion_area_convexa": hull_fraction,
        "mediana_residuo_ransac_px": float(np.median(residuals[inliers])) if inliers.any() else "",
        "mediana_residuo_ajuste_directo_px": float(np.median(direct_residual)) if direct_residual.size else "",
    }
    return row, key_a, key_b, matches, inliers, estimated


def draw_pair(canvas, x, y, image_a, image_b, key_a, key_b, matches, inliers,
              title, show_outliers=False, color_by_class=True):
    scale = 0.50
    w, h = round(WIDTH * scale), round(HEIGHT * scale)
    left = cv2.resize(cv2.cvtColor(image_a, cv2.COLOR_GRAY2BGR), (w, h))
    right = cv2.resize(cv2.cvtColor(image_b, cv2.COLOR_GRAY2BGR), (w, h))
    rx = x + w + 18
    canvas[y + 28:y + 28 + h, x:x + w] = left
    canvas[y + 28:y + 28 + h, rx:rx + w] = right
    cv2.putText(canvas, title, (x, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (35, 48, 62), 1, cv2.LINE_AA)
    indexes = list(range(len(matches)))
    if len(indexes) > MAX_DRAW:
        selected = np.linspace(0, len(indexes) - 1, MAX_DRAW, dtype=int)
        indexes = selected.tolist()
    for i in indexes:
        if not show_outliers and not inliers[i]:
            continue
        match = matches[i]
        color = ((42, 150, 65) if inliers[i] else (40, 55, 220)) if color_by_class else (110, 125, 140)
        p1, p2 = key_a[match.queryIdx].pt, key_b[match.trainIdx].pt
        a = (x + round(p1[0] * scale), y + 28 + round(p1[1] * scale))
        b = (rx + round(p2[0] * scale), y + 28 + round(p2[1] * scale))
        cv2.circle(canvas, a, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, b, 3, color, -1, cv2.LINE_AA)
        cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)
    status = (f"candidatos={len(matches)}; inliers={int(inliers.sum())}; mostrados={len(indexes)}"
              if color_by_class else f"candidatos={len(matches)}; mostrados={len(indexes)}")
    cv2.putText(canvas, status,
                (x, y + h + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (45, 55, 65), 1, cv2.LINE_AA)


def render_matches(method, evaluated, output):
    canvas = np.full((1310, 790, 3), (248, 249, 251), np.uint8)
    cv2.putText(canvas, f"{method}: candidatos KNN/ratio y consenso RANSAC",
                (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (35, 48, 62), 2, cv2.LINE_AA)
    for row_idx, (name, image_a, image_b, result) in enumerate(evaluated):
        key_a, key_b, matches, inliers, _ = result
        draw_pair(canvas, 24, 55 + row_idx * 620, image_a, image_b,
                  key_a, key_b, matches, np.ones(len(matches), bool),
                  f"{name}: candidatos antes de RANSAC", True, False)
        draw_pair(canvas, 24, 365 + row_idx * 620, image_a, image_b,
                  key_a, key_b, matches, inliers,
                  f"{name}: verde=inlier del modelo; rojo=outlier", True)
    cv2.putText(canvas, "Los outliers son respecto a una homografia global; en la escena con paralaje pueden pertenecer a otro plano.",
                (24, 1290), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (65, 75, 85), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"No se pudo guardar {output}")


def render_rectification(evaluated_orb, output):
    panels = []
    for name, image_a, image_b, result in evaluated_orb:
        h = result[-1]
        registered = cv2.warpPerspective(image_b, np.linalg.inv(h), (WIDTH, HEIGHT))
        overlay = cv2.addWeighted(image_a, 0.5, registered, 0.5, 0)
        diff = cv2.absdiff(image_a, registered)
        panels.append((name, image_a, registered, overlay, diff))
    canvas = np.full((730, 1480, 3), (248, 249, 251), np.uint8)
    cv2.putText(canvas, "Rectificacion con la homografia RANSAC estimada",
                (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (35, 48, 62), 2, cv2.LINE_AA)
    for row, (name, source, registered, overlay, diff) in enumerate(panels):
        y = 58 + row * 330
        cv2.putText(canvas, f"{name}: referencia | imagen B alineada | superposicion | diferencia",
                    (24, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (45, 55, 65), 1, cv2.LINE_AA)
        for col, image in enumerate((source, registered, overlay, diff)):
            colored = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            resized = cv2.resize(colored, (350, 233))
            x = 24 + col * 365
            canvas[y + 28:y + 261, x:x + 350] = resized
    cv2.putText(canvas, "En paralaje, RANSAC alinea principalmente el plano dominante; objetos a otra profundidad dejan doble borde/residuo.",
                (24, 710), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (65, 75, 85), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"No se pudo guardar {output}")


def render_pipeline(output: Path):
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 430" role="img" aria-labelledby="t d">
<title id="t">Flujo de estimacion robusta de una homografia con RANSAC</title>
<desc id="d">RANSAC toma una muestra minima, estima una homografia, calcula errores de reproyeccion, clasifica inliers y repite para conservar y refinar el consenso.</desc>
<defs><style>text{font-family:DejaVu Sans,sans-serif;fill:#25384b}.title{font-size:27px;font-weight:700}.head{font-size:18px;font-weight:700}.body{font-size:15px}.small{font-size:13px;fill:#617286}.box{fill:#fff;stroke:#d2dce6;stroke-width:2}.arrow{stroke:#326b92;stroke-width:3;fill:none;marker-end:url(#m)}.loop{stroke:#73879a;stroke-width:2.5;fill:none;marker-end:url(#g)}</style><marker id="m" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#326b92"/></marker><marker id="g" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#73879a"/></marker></defs>
<rect width="1120" height="430" fill="#f2f5f8"/><text x="28" y="42" class="title">De correspondencias candidatas a un modelo consistente</text>
<g transform="translate(24 86)"><rect width="190" height="112" rx="13" class="box"/><text x="18" y="34" class="head">1. Muestrear</text><text x="18" y="64" class="body">Elegir puntos distintos</text><text x="18" y="88" class="body">y no degenerados.</text></g>
<g transform="translate(246 86)"><rect width="190" height="112" rx="13" class="box"/><text x="18" y="34" class="head">2. Estimar H</text><text x="18" y="64" class="body">Ajustar una hipotesis</text><text x="18" y="88" class="body">con la muestra minima.</text></g>
<g transform="translate(468 86)"><rect width="190" height="112" rx="13" class="box"/><text x="18" y="34" class="head">3. Medir residuo</text><text x="18" y="64" class="body">Proyectar puntos y</text><text x="18" y="88" class="body">medir error en pixeles.</text></g>
<g transform="translate(690 86)"><rect width="190" height="112" rx="13" class="box"/><text x="18" y="34" class="head">4. Clasificar</text><text x="18" y="64" class="body">Dentro del umbral:</text><text x="18" y="88" class="body">inlier de esa hipotesis.</text></g>
<g transform="translate(912 86)"><rect width="184" height="112" rx="13" class="box"/><text x="18" y="34" class="head">5. Refinar</text><text x="18" y="64" class="body">Conservar consenso</text><text x="18" y="88" class="body">y reevaluar el modelo.</text></g>
<path d="M214 142 H239" class="arrow"/><path d="M436 142 H461" class="arrow"/><path d="M658 142 H683" class="arrow"/><path d="M880 142 H905" class="arrow"/>
<path d="M782 211 V275 H332 V207" class="loop"/><text x="433" y="266" class="small">repetir hasta agotar iteraciones o alcanzar la confianza configurada</text>
<rect x="42" y="310" width="1036" height="84" rx="14" fill="#e5edf4"/><text x="64" y="342" class="head">Un inlier solo es consistente con H y el umbral elegidos.</text><text x="64" y="371" class="body">Si hay paralaje o varios planos, una misma escena puede contener matches correctos que no pertenecen al consenso dominante.</text>
</svg>'''
    output.write_text(svg, encoding="utf-8")


def render_input_pairs(scenarios, output: Path):
    canvas = np.full((1005, 1480, 3), (248, 249, 251), np.uint8)
    cv2.putText(canvas, "Escenas sinteticas: un plano y dos profundidades con paralaje",
                (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (35, 48, 62), 2, cv2.LINE_AA)
    for row, (name, image_a, image_b, *_rest) in enumerate(scenarios):
        y = 62 + row * 458
        cv2.putText(canvas, f"{name} (imagen A a la izquierda; B a la derecha)", (25, y + 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (45, 55, 65), 1, cv2.LINE_AA)
        for col, image in enumerate((image_a, image_b)):
            colored = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            resized = cv2.resize(colored, (680, 453))
            x = 24 + col * 720
            canvas[y + 25:y + 478, x:x + 680] = resized
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"No se pudo guardar {output}")


def write_rows(path: Path, rows):
    columns = ["escenario", "descriptor", "umbral_px", "candidatos_ratio", "inliers_ransac",
               "precision_inliers_sobre_verdad_sintetica", "matches_correctos_en_escena",
               "matches_correctos_rechazados", "inliers_en_primer_plano", "celdas_cubiertas_4x4",
               "fraccion_area_convexa", "mediana_residuo_ransac_px", "mediana_residuo_ajuste_directo_px"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = make_pairs()
    render_input_pairs(scenarios, output_dir / "4_Parejas_Entrada.png")
    rows = []
    figures = {"SIFT": [], "ORB": []}
    rectification = []
    for name, image_a, image_b, h_bg, h_gt_bg, h_gt_fg, fg_mask in scenarios:
        cv2.imwrite(str(output_dir / f"4_{name}_A.png"), image_a)
        cv2.imwrite(str(output_dir / f"4_{name}_B.png"), image_b)
        for method in ("SIFT", "ORB"):
            method_evals = []
            for threshold in (2.0, RANSAC_THRESHOLD, 8.0):
                row, kp_a, kp_b, matches, inliers, estimated = evaluate_scenario(
                    name, image_a, image_b, h_gt_bg, h_gt_fg, fg_mask, method, threshold)
                rows.append(row)
                if threshold == RANSAC_THRESHOLD:
                    method_evals.append((kp_a, kp_b, matches, inliers, estimated))
            figures[method].append((name, image_a, image_b, method_evals[0]))
            if method == "ORB":
                rectification.append((name, image_a, image_b, method_evals[0]))
    for method, entries in figures.items():
        render_matches(method, entries, output_dir / f"4_Matches_RANSAC_{method}.png")
    render_rectification(rectification, output_dir / "4_Rectificacion_Planar_Y_Paralaje.png")
    render_pipeline(output_dir / "4_Flujo_RANSAC.svg")
    write_rows(output_dir / "4_metricas_ransac.csv", rows)
    for row in rows:
        if row["umbral_px"] == RANSAC_THRESHOLD:
            print(f"{row['escenario']}/{row['descriptor']}: {row['candidatos_ratio']} candidatos, "
                  f"{row['inliers_ransac']} inliers, precision sintetica "
                  f"{row['precision_inliers_sobre_verdad_sintetica']:.3f}, "
                  f"cobertura {row['celdas_cubiertas_4x4']}/16")
    print(f"OpenCV {cv2.__version__}; resultados: {output_dir}")


def default_output_dir() -> Path:
    root = Path(__file__).resolve().parents[2]
    public = root / "assets" / "16_matching_homografia"
    if public.is_dir():
        return public
    return root / "Figuras" / "6_Caracteristicas_Locales_Y_Correspondencias"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
