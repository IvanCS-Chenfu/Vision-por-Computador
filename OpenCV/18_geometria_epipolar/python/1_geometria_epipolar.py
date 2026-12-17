#!/usr/bin/env python3
"""Estima geometria epipolar con correspondencias sinteticas conocidas."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 640, 480
K = np.array([[720.0, 0.0, WIDTH / 2],
              [0.0, 720.0, HEIGHT / 2],
              [0.0, 0.0, 1.0]], dtype=np.float64)
R, _ = cv2.Rodrigues(np.array([0.015, -0.035, 0.008], dtype=np.float64))
T = np.array([-0.35, 0.01, 0.03], dtype=np.float64)
SCRIPT = Path(__file__).resolve()
if SCRIPT.parent.name == "python" and SCRIPT.parent.parent.name == "18_geometria_epipolar":
    OUTPUT = SCRIPT.parents[2] / "assets" / "18_geometria_epipolar"
else:
    OUTPUT = SCRIPT.parents[2] / "Figuras" / "8_Geometria_Multivista_Estereo_Y_Profundidad"


def project(points_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p1, _ = cv2.projectPoints(points_3d, np.zeros(3), np.zeros(3), K, None)
    rvec, _ = cv2.Rodrigues(R)
    p2, _ = cv2.projectPoints(points_3d, rvec, T, K, None)
    return p1.reshape(-1, 2), p2.reshape(-1, 2)


def noisy_correspondences(points_3d: np.ndarray, seed: int,
                          outlier_fraction: float = 0.2
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p1, p2 = project(points_3d)
    p1 += rng.normal(0.0, 0.35, p1.shape)
    p2 += rng.normal(0.0, 0.35, p2.shape)
    true_match = np.ones(len(p1), dtype=bool)
    outliers = rng.choice(len(p1), int(round(outlier_fraction * len(p1))), replace=False)
    p2[outliers] = np.column_stack((rng.uniform(0, WIDTH, len(outliers)),
                                    rng.uniform(0, HEIGHT, len(outliers))))
    true_match[outliers] = False
    return p1.astype(np.float32), p2.astype(np.float32), true_match


def nonplanar_points(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.uniform(-2.1, 2.1, count),
                            rng.uniform(-1.45, 1.45, count),
                            rng.uniform(4.5, 9.0, count))).astype(np.float64)


def planar_points(count: int, seed: int, z: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.uniform(-2.0, 2.0, count),
                            rng.uniform(-1.35, 1.35, count),
                            np.full(count, z))).astype(np.float64)


def sampson_distance(fundamental: np.ndarray, p1: np.ndarray,
                     p2: np.ndarray) -> np.ndarray:
    x1 = np.column_stack((p1.astype(np.float64), np.ones(len(p1))))
    x2 = np.column_stack((p2.astype(np.float64), np.ones(len(p2))))
    fx1 = (fundamental @ x1.T).T
    ftx2 = (fundamental.T @ x2.T).T
    numerator = np.sum(x2 * fx1, axis=1) ** 2
    denominator = fx1[:, 0] ** 2 + fx1[:, 1] ** 2 + ftx2[:, 0] ** 2 + ftx2[:, 1] ** 2
    return numerator / np.maximum(denominator, 1e-12)


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix / max(np.linalg.norm(matrix), 1e-12)


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def epipole_candidates() -> list[tuple[str, np.ndarray]]:
    true_epipole = K @ T
    return [
        ("epipolo_real", true_epipole),
        ("epipolo_centro_imagen", np.array([WIDTH / 2, HEIGHT / 2, 1.0])),
        ("epipolo_borde", np.array([WIDTH * 1.4, HEIGHT * 0.15, 1.0])),
    ]


def planar_homography(z: float) -> np.ndarray:
    # Para X1=(X,Y,z), X2=R X1+t induce H=K(R+t e3^T/z)K^-1.
    translation_column = T.reshape(3, 1) @ np.array([[0.0, 0.0, 1.0]]) / z
    return K @ (R + translation_column) @ np.linalg.inv(K)


def candidate_fundamental(epipole: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return normalize_matrix(skew(epipole) @ homography)


def metrics_row(scenario: str, model: str, threshold: str, count: int,
                inliers: int, precision: str, recall: str, train_values: np.ndarray,
                units: str, holdout_values: np.ndarray | None = None) -> dict[str, str | int]:
    holdout = holdout_values if holdout_values is not None else np.array([], dtype=float)
    return {
        "escenario": scenario,
        "modelo": model,
        "umbral_px": threshold,
        "correspondencias": str(count),
        "inliers": str(inliers),
        "precision_inliers_pct": precision,
        "recall_inliers_pct": recall,
        "sampson_mediana": f"{float(np.median(train_values)):.6f}" if len(train_values) else "",
        "sampson_unidad": units,
        "sampson_p90": f"{float(np.percentile(train_values, 90)):.6f}" if len(train_values) else "",
        "holdout_sampson_mediana": f"{float(np.median(holdout)):.6f}" if len(holdout) else "",
        "holdout_sampson_p90": f"{float(np.percentile(holdout, 90)):.6f}" if len(holdout) else "",
    }


def estimate_general() -> tuple[list[dict[str, str | int]], np.ndarray,
                                np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points_3d = nonplanar_points(180, 8101)
    p1, p2, truth = noisy_correspondences(points_3d, 8102, 0.22)
    rows: list[dict[str, str | int]] = []
    selected_f = None
    selected_mask = None
    for threshold in (1.0, 2.0, 4.0):
        cv2.setRNGSeed(8100 + int(threshold * 10))
        f, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC,
                                          threshold, 0.999, 3000)
        if f is None or f.shape != (3, 3) or mask is None:
            raise RuntimeError(f"No se pudo estimar F con umbral {threshold}")
        predicted = mask.reshape(-1).astype(bool)
        true_positive = int(np.count_nonzero(predicted & truth))
        precision = 100.0 * true_positive / max(1, int(predicted.sum()))
        recall = 100.0 * true_positive / max(1, int(truth.sum()))
        values = sampson_distance(f, p1[predicted], p2[predicted])
        rows.append(metrics_row("volumen_3d", "F_RANSAC", f"{threshold:.1f}", len(p1),
                                int(predicted.sum()), f"{precision:.2f}", f"{recall:.2f}",
                                values, "px2"))
        if threshold == 2.0:
            selected_f, selected_mask = f, predicted

    cv2.setRNGSeed(8117)
    e, e_mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.5, 3000)
    if e is None or e_mask is None:
        raise RuntimeError("No se pudo estimar E con findEssentialMat")
    if e.shape[0] > 3:
        e = e[:3, :]
    e_predicted = e_mask.reshape(-1).astype(bool)
    e_true_positive = int(np.count_nonzero(e_predicted & truth))
    e_precision = 100.0 * e_true_positive / max(1, int(e_predicted.sum()))
    e_recall = 100.0 * e_true_positive / max(1, int(truth.sum()))
    f_from_e = np.linalg.inv(K).T @ e @ np.linalg.inv(K)
    e_values = sampson_distance(f_from_e, p1[e_predicted], p2[e_predicted])
    rows.append(metrics_row("volumen_3d", "E_RANSAC_con_K", "1.5", len(p1),
                            int(e_predicted.sum()), f"{e_precision:.2f}", f"{e_recall:.2f}",
                            e_values, "px2"))
    assert selected_f is not None and selected_mask is not None
    return rows, p1, p2, truth, selected_f, selected_mask


def estimate_planar_degeneracy() -> list[dict[str, str | int]]:
    plane = planar_points(120, 8201, 6.0)
    holdout = nonplanar_points(100, 8202)
    p1, p2 = project(plane)
    v1, v2 = project(holdout)
    rng = np.random.default_rng(8203)
    p1 += rng.normal(0.0, 0.2, p1.shape)
    p2 += rng.normal(0.0, 0.2, p2.shape)
    v1 += rng.normal(0.0, 0.2, v1.shape)
    v2 += rng.normal(0.0, 0.2, v2.shape)
    h = planar_homography(6.0)
    rows = []
    for label, epipole in epipole_candidates():
        f = candidate_fundamental(epipole, h)
        train = sampson_distance(f, p1, p2)
        validation = sampson_distance(f, v1, v2)
        rows.append(metrics_row("plano_vs_puntos_3d_reservados", label, "", len(p1),
                                len(p1), "", "", train, "px2", validation))
    return rows


def draw_line(image: np.ndarray, line: np.ndarray, color: tuple[int, int, int]) -> None:
    a, b, c = line
    points = []
    if abs(b) > 1e-9:
        points.extend([(0, int(round(-c / b))),
                       (WIDTH - 1, int(round(-(c + a * (WIDTH - 1)) / b)))])
    if abs(a) > 1e-9:
        points.extend([(int(round(-c / a)), 0),
                       (int(round(-(c + b * (HEIGHT - 1)) / a)), HEIGHT - 1)])
    valid = []
    for x, y in points:
        if -2 <= x < WIDTH + 2 and -2 <= y < HEIGHT + 2 and (x, y) not in valid:
            valid.append((x, y))
    if len(valid) >= 2:
        cv2.line(image, valid[0], valid[1], color, 1, cv2.LINE_AA)


def scene_canvas(points: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                 lines: np.ndarray, line_indices: list[int],
                 indices: list[int], title: str) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 246, dtype=np.uint8)
    for x in range(40, WIDTH, 40):
        cv2.line(image, (x, 0), (x, HEIGHT - 1), (232, 232, 232), 1)
    for y in range(40, HEIGHT, 40):
        cv2.line(image, (0, y), (WIDTH - 1, y), (232, 232, 232), 1)
    cv2.putText(image, title, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (20, 20, 20), 1, cv2.LINE_AA)
    line_by_index = dict(zip(line_indices, lines))
    for idx in indices:
        good = bool(mask[idx] and truth[idx])
        color = (35, 150, 45) if good else (30, 40, 220)
        draw_line(image, line_by_index[idx], color)
    for idx, (x, y) in enumerate(points):
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            if idx in indices:
                color = (35, 150, 45) if mask[idx] and truth[idx] else (30, 40, 220)
                cv2.circle(image, (int(round(x)), int(round(y))), 5, color, 2, cv2.LINE_AA)
                cv2.putText(image, str(idx), (int(x) + 5, int(y) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1, cv2.LINE_AA)
            else:
                cv2.circle(image, (int(round(x)), int(round(y))), 2, (120, 120, 120), -1)
    return image


def make_figure(p1: np.ndarray, p2: np.ndarray, truth: np.ndarray,
                fundamental: np.ndarray, mask: np.ndarray, path: Path) -> None:
    false_indices = np.flatnonzero(~truth)
    true_indices = np.flatnonzero(mask & truth)
    selected = list(true_indices[:7]) + list(false_indices[:3])
    lines_in_view2 = cv2.computeCorrespondEpilines(p1[selected].reshape(-1, 1, 2), 1,
                                                    fundamental).reshape(-1, 3)
    lines_in_view1 = cv2.computeCorrespondEpilines(p2[selected].reshape(-1, 1, 2), 2,
                                                    fundamental).reshape(-1, 3)
    left = scene_canvas(p1, truth, mask, lines_in_view1, selected, selected,
                        "Vista 1: puntos y lineas inducidas desde la vista 2")
    right = scene_canvas(p2, truth, mask, lines_in_view2, selected, selected,
                         "Vista 2: lineas epipolares de puntos de la vista 1")
    combined = cv2.hconcat((left, right))
    cv2.putText(combined, "Verde: inlier RANSAC con pareja verdadera | Rojo: correspondencia falsa/outlier",
                (18, HEIGHT - 12), cv2.FONT_HERSHEY_SIMPLEX, .48, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), combined)


def write_svg(path: Path) -> None:
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="560" viewBox="0 0 1200 560">
<rect width="1200" height="560" fill="#fbfcfe"/>
<text x="600" y="42" text-anchor="middle" font-family="sans-serif" font-size="27" font-weight="bold" fill="#172b4d">Geometría epipolar de dos vistas</text>
<polygon points="210,370 530,325 665,120 365,170" fill="#65b5e8" fill-opacity="0.16" stroke="#3984bd" stroke-width="2"/>
<text x="400" y="255" font-family="sans-serif" font-size="16" fill="#24618f">plano epipolar</text>
<line x1="220" y1="365" x2="810" y2="365" stroke="#58677c" stroke-width="3"/>
<text x="500" y="398" text-anchor="middle" font-family="sans-serif" font-size="17" fill="#37465a">baseline</text>
<polygon points="275,285 335,300 335,430 275,415" fill="#fff" stroke="#283b55" stroke-width="3"/>
<polygon points="875,285 935,300 935,430 875,415" fill="#fff" stroke="#283b55" stroke-width="3"/>
<text x="300" y="455" text-anchor="middle" font-family="sans-serif" font-size="17" fill="#172b4d">imagen 1</text>
<text x="900" y="455" text-anchor="middle" font-family="sans-serif" font-size="17" fill="#172b4d">imagen 2</text>
<circle cx="220" cy="365" r="10" fill="#ef8f24"/><circle cx="810" cy="365" r="10" fill="#ef8f24"/>
<text x="205" y="345" font-family="sans-serif" font-size="18" fill="#172b4d">C₁</text><text x="810" y="345" font-family="sans-serif" font-size="18" fill="#172b4d">C₂</text>
<circle cx="665" cy="120" r="9" fill="#cb3b4b"/><text x="680" y="112" font-family="sans-serif" font-size="17" fill="#172b4d">P (punto 3D)</text>
<line x1="220" y1="365" x2="665" y2="120" stroke="#2d6c9e" stroke-width="2"/><line x1="810" y1="365" x2="665" y2="120" stroke="#2d6c9e" stroke-width="2"/>
<circle cx="300" cy="366" r="7" fill="#3b9b62"/><circle cx="900" cy="366" r="7" fill="#3b9b62"/>
<line x1="279" y1="329" x2="332" y2="390" stroke="#bd4653" stroke-width="4"/><line x1="878" y1="330" x2="934" y2="390" stroke="#bd4653" stroke-width="4"/>
<text x="286" y="315" font-family="sans-serif" font-size="16" fill="#bd4653">l₁</text><text x="910" y="315" font-family="sans-serif" font-size="16" fill="#bd4653">l₂</text>
<text x="300" y="480" text-anchor="middle" font-family="sans-serif" font-size="15" fill="#526277">epipolo e₁</text><text x="900" y="480" text-anchor="middle" font-family="sans-serif" font-size="15" fill="#526277">epipolo e₂</text>
<text x="600" y="520" text-anchor="middle" font-family="serif" font-size="22" fill="#172b4d">x₂ᵀ F x₁ = 0  ·  una correspondencia válida debe quedar sobre su línea epipolar</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def run(output: Path) -> list[dict[str, str | int]]:
    output.mkdir(parents=True, exist_ok=True)
    rows, p1, p2, truth, fundamental, inliers = estimate_general()
    rows.extend(estimate_planar_degeneracy())
    fields = ["escenario", "modelo", "umbral_px", "correspondencias", "inliers",
              "precision_inliers_pct", "recall_inliers_pct", "sampson_mediana",
              "sampson_unidad", "sampson_p90", "holdout_sampson_mediana",
              "holdout_sampson_p90"]
    with (output / "1_metricas.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    make_figure(p1, p2, truth, fundamental, inliers,
                output / "1_lineas_epipolares_ransac.png")
    write_svg(output / "1_diagrama_geometria_epipolar.svg")
    print(f"Filas CSV: {len(rows)} | correspondencias 3D: {len(p1)} | salida: {output.resolve()}")
    for row in rows:
        print(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    run(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
