#!/usr/bin/env python3
"""Reproyecta disparidad a 3D y mide sensibilidad a errores controlados."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 400, 240
FX, FY = 320.0, 320.0  # píxeles
BASELINE_M = 0.12
CX, CY = (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0
INVALID = -1.0
SCRIPT = Path(__file__).resolve()
if SCRIPT.parent.name == "python" and SCRIPT.parent.parent.name == "19_estereo":
    OUTPUT = SCRIPT.parents[2] / "assets" / "19_estereo"
else:
    OUTPUT = SCRIPT.parents[2] / "Figuras" / "8_Geometria_Multivista_Estereo_Y_Profundidad"


def camera_parameters(focal_scale: float = 1.0,
                      baseline_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = np.array([[FX * focal_scale, 0.0, CX],
                  [0.0, FY * focal_scale, CY],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    rotation = np.eye(3, dtype=np.float64)
    translation = np.array([-BASELINE_M * baseline_scale, 0.0, 0.0], dtype=np.float64)
    return k, rotation, translation


def make_reference() -> tuple[np.ndarray, np.ndarray]:
    depth = np.full((HEIGHT, WIDTH), 4.8, dtype=np.float32)
    depth[38:166, 48:157] = 3.2
    depth[82:205, 222:305] = 1.92
    x = np.arange(WIDTH, dtype=np.float32)[None, :]
    depth[25:72, 275:365] = 2.55 + 0.003 * (x[:, 275:365] - 275)
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    valid[:, :18] = False
    valid[:, -18:] = False
    valid[:12, :] = False
    valid[-12:, :] = False
    # A thin invalid strip models an occlusion/no-correspondence region.
    valid[50:200, 190:196] = False
    disparity = FX * BASELINE_M / depth
    disparity = disparity.astype(np.float32)
    disparity[~valid] = INVALID
    return depth, disparity


def make_q(focal_scale: float = 1.0,
           baseline_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, rotation, translation = camera_parameters(focal_scale, baseline_scale)
    _, _, p1, p2, q, _, _ = cv2.stereoRectify(
        k, np.zeros(5, dtype=np.float64), k, np.zeros(5, dtype=np.float64),
        (WIDTH, HEIGHT), rotation, translation, flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0, newImageSize=(WIDTH, HEIGHT))
    return q, p1, p2


def reproject(disparity: np.ndarray, q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    safe = disparity.copy()
    safe[~valid] = 1.0
    points = cv2.reprojectImageTo3D(safe, q, handleMissingValues=False,
                                    ddepth=cv2.CV_32F)
    points[~valid] = np.nan
    return points


def noise_map(amplitude_px: float) -> np.ndarray:
    yy, xx = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    pattern = np.sin(xx * 0.071 + yy * 0.037) * np.cos(yy * 0.053 - xx * 0.019)
    return amplitude_px * pattern


def summarize_case(label: str, disparity: np.ndarray, q: np.ndarray,
                   true_depth: np.ndarray, valid: np.ndarray) -> dict[str, object]:
    points = reproject(disparity, q, valid)
    estimated_depth = points[:, :, 2]
    scored = valid & np.isfinite(estimated_depth) & (estimated_depth > 0)
    error = np.abs(estimated_depth[scored] - true_depth[scored])
    relative = error / true_depth[scored] * 100.0
    height, width = true_depth.shape
    return {
        "caso": label,
        "muestras_validas": int(scored.sum()),
        "cobertura_pct": 100.0 * float(scored.sum()) / float(valid.sum()),
        "error_profundidad_medio_m": float(error.mean()),
        "error_profundidad_rmse_m": float(np.sqrt(np.mean(error**2))),
        "error_profundidad_p90_m": float(np.percentile(error, 90)),
        "error_relativo_medio_pct": float(relative.mean()),
        "ancho_px": width,
        "alto_px": height,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = ["caso", "muestras_validas", "cobertura_pct", "error_profundidad_medio_m",
              "error_profundidad_rmse_m", "error_profundidad_p90_m",
              "error_relativo_medio_pct", "ancho_px", "alto_px"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_sparse_points(p1: np.ndarray, p2: np.ndarray) -> list[dict[str, int | float]]:
    samples = [(180.0, 30.0, 4.8), (112.0, 138.0, 3.2),
               (258.0, 140.0, 1.92), (327.0, 50.0, 2.706),
               (184.0, 190.0, 4.8), (340.0, 185.0, 4.8)]
    rows: list[dict[str, int | float]] = []
    for index, (u, v, z) in enumerate(samples, start=1):
        x = (u - CX) * z / FX
        y = (v - CY) * z / FY
        object_point = np.array([[[x, y, z]]], dtype=np.float64)
        image_left, _ = cv2.projectPoints(object_point, np.zeros(3), np.zeros(3),
                                          camera_parameters()[0], np.zeros(5))
        image_right, _ = cv2.projectPoints(object_point, np.zeros(3),
                                           np.array([-BASELINE_M, 0.0, 0.0]),
                                           camera_parameters()[0], np.zeros(5))
        homogeneous = cv2.triangulatePoints(
            p1, p2, image_left.reshape(2, 1), image_right.reshape(2, 1))
        reconstructed = (homogeneous[:3, 0] / homogeneous[3, 0]).astype(np.float64)
        reproj_left = p1 @ np.r_[reconstructed, 1.0]
        reproj_left = reproj_left[:2] / reproj_left[2]
        reproj_right = p2 @ np.r_[reconstructed, 1.0]
        reproj_right = reproj_right[:2] / reproj_right[2]
        reprojection_rms = float(np.sqrt((np.sum((reproj_left - image_left.reshape(2))**2)
                                           + np.sum((reproj_right - image_right.reshape(2))**2)) / 4))
        rows.append({
            "punto": index, "u_izquierda_px": float(image_left[0, 0, 0]),
            "v_izquierda_px": float(image_left[0, 0, 1]),
            "u_derecha_px": float(image_right[0, 0, 0]),
            "v_derecha_px": float(image_right[0, 0, 1]),
            "x_real_m": x, "y_real_m": y, "z_real_m": z,
            "x_estimado_m": float(reconstructed[0]), "y_estimado_m": float(reconstructed[1]),
            "z_estimado_m": float(reconstructed[2]),
            "error_3d_m": float(np.linalg.norm(reconstructed - np.array([x, y, z]))),
            "error_reproyeccion_rms_px": reprojection_rms,
        })
    return rows


def write_sparse_csv(path: Path, rows: list[dict[str, int | float]]) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_ply(path: Path, points: np.ndarray, valid: np.ndarray) -> int:
    height, width = valid.shape
    yy, xx = np.indices((height, width))
    selected = valid & np.isfinite(points[:, :, 2]) & (points[:, :, 2] > 0)
    selected[1::2, :] = False
    selected[:, 1::2] = False
    xyz = points[selected]
    depths = xyz[:, 2]
    normalized = np.clip((depths - 1.8) / (4.8 - 1.8), 0.0, 1.0)
    colors = np.column_stack((30 + 210 * normalized,
                              225 - 150 * normalized,
                              245 - 205 * normalized)).astype(np.uint8)
    with path.open("w", encoding="ascii", newline="\n") as file:
        file.write("ply\nformat ascii 1.0\n")
        file.write(f"element vertex {len(xyz)}\n")
        file.write("property float x\nproperty float y\nproperty float z\n")
        file.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(xyz, colors):
            file.write(f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f} "
                       f"{color[0]} {color[1]} {color[2]}\n")
    return len(xyz)


def draw_chart(rows: list[dict[str, object]], path: Path) -> None:
    width, height = 1000, 580
    chart = np.full((height, width, 3), 250, dtype=np.uint8)
    plot = (90, 60, 850, 410)
    x0, y0, plot_w, plot_h = plot
    cv2.putText(chart, "Disparidad y sensibilidad de profundidad (f=320 px, B=0,12 m)",
                (32, 34), cv2.FONT_HERSHEY_SIMPLEX, .68, (25, 25, 25), 2, cv2.LINE_AA)
    z_min, z_max = 1.5, 7.0
    d_min, d_max = 6.0, 26.0
    for z in np.arange(2.0, 6.1, 1.0):
        y = y0 + int((z_max - z) / (z_max - z_min) * plot_h)
        cv2.line(chart, (x0, y), (x0 + plot_w, y), (218, 218, 218), 1)
        cv2.putText(chart, f"{z:.0f}", (52, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (60, 60, 60), 1, cv2.LINE_AA)
    for d in range(6, 27, 2):
        x = x0 + int((d - d_min) / (d_max - d_min) * plot_w)
        cv2.line(chart, (x, y0), (x, y0 + plot_h), (232, 232, 232), 1)
        cv2.putText(chart, str(d), (x - 6, y0 + plot_h + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    .4, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.line(chart, (x0, y0), (x0, y0 + plot_h), (35, 35, 35), 2)
    cv2.line(chart, (x0, y0 + plot_h), (x0 + plot_w, y0 + plot_h), (35, 35, 35), 2)

    def coord(disparity: np.ndarray, depth: np.ndarray) -> np.ndarray:
        px = x0 + (disparity - d_min) / (d_max - d_min) * plot_w
        py = y0 + (z_max - depth) / (z_max - z_min) * plot_h
        return np.column_stack((px, py)).astype(np.int32)

    disparities = np.linspace(d_min, d_max, 240)
    depths = FX * BASELINE_M / disparities
    cv2.polylines(chart, [coord(disparities, depths)], False, (210, 105, 35), 3, cv2.LINE_AA)
    for noise, color in [(0.5, (65, 145, 55)), (1.0, (40, 90, 210))]:
        upper_d = np.maximum(0.01, disparities - noise)
        lower_d = disparities + noise
        upper_z = FX * BASELINE_M / upper_d
        lower_z = FX * BASELINE_M / lower_d
        upper_pts, lower_pts = coord(disparities, upper_z), coord(disparities, lower_z)
        cv2.polylines(chart, [upper_pts], False, color, 1, cv2.LINE_AA)
        cv2.polylines(chart, [lower_pts], False, color, 1, cv2.LINE_AA)
    cv2.putText(chart, "Profundidad Z (m)", (20, 260), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(chart, "Disparidad d (px)", (430, 525), cv2.FONT_HERSHEY_SIMPLEX,
                .5, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.line(chart, (720, 48), (770, 48), (210, 105, 35), 3)
    cv2.putText(chart, "Z=fB/d", (780, 53), cv2.FONT_HERSHEY_SIMPLEX, .42, (30, 30, 30), 1)
    cv2.line(chart, (720, 70), (770, 70), (65, 145, 55), 1)
    cv2.putText(chart, "d +/- 0,5 px", (780, 75), cv2.FONT_HERSHEY_SIMPLEX, .42, (30, 30, 30), 1)
    cv2.line(chart, (720, 92), (770, 92), (40, 90, 210), 1)
    cv2.putText(chart, "d +/- 1 px", (780, 97), cv2.FONT_HERSHEY_SIMPLEX, .42, (30, 30, 30), 1)
    cv2.putText(chart, "El mismo error de disparidad abre una banda mayor en puntos lejanos.",
                (115, 565), cv2.FONT_HERSHEY_SIMPLEX, .48, (35, 35, 35), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), chart):
        raise RuntimeError(f"No se pudo guardar {path}")


def write_ray_diagram(path: Path) -> None:
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">
<rect width="900" height="520" fill="#fbfcfe"/>
<text x="450" y="38" text-anchor="middle" font-family="sans-serif" font-size="23" font-weight="bold" fill="#243247">Triangulación: la incertidumbre crece con la distancia</text>
<line x1="180" y1="435" x2="700" y2="435" stroke="#34495e" stroke-width="4"/>
<circle cx="300" cy="435" r="9" fill="#1777b8"/><circle cx="580" cy="435" r="9" fill="#e67e22"/>
<text x="285" y="468" font-family="sans-serif" font-size="16" fill="#1777b8">Cámara izquierda</text>
<text x="565" y="468" font-family="sans-serif" font-size="16" fill="#bd6415">Cámara derecha</text>
<line x1="300" y1="455" x2="580" y2="455" stroke="#34495e" stroke-width="1.5"/><line x1="300" y1="448" x2="300" y2="462" stroke="#34495e"/><line x1="580" y1="448" x2="580" y2="462" stroke="#34495e"/>
<text x="440" y="480" text-anchor="middle" font-family="sans-serif" font-size="16" fill="#34495e">baseline B</text>
<polygon points="300,435 438,210 456,220" fill="#f2c94c" opacity=".28"/>
<line x1="300" y1="435" x2="448" y2="215" stroke="#1777b8" stroke-width="2.5"/>
<line x1="580" y1="435" x2="448" y2="215" stroke="#e67e22" stroke-width="2.5"/>
<circle cx="448" cy="215" r="7" fill="#2a9d8f"/><text x="466" y="210" font-family="sans-serif" font-size="16" fill="#176f65">punto cercano</text>
<line x1="300" y1="435" x2="412" y2="90" stroke="#1777b8" stroke-width="2.5"/>
<line x1="580" y1="435" x2="412" y2="90" stroke="#e67e22" stroke-width="2.5"/>
<line x1="580" y1="435" x2="397" y2="96" stroke="#bd6415" stroke-width="1.5" stroke-dasharray="7,6"/>
<line x1="580" y1="435" x2="427" y2="84" stroke="#bd6415" stroke-width="1.5" stroke-dasharray="7,6"/>
<polygon points="401,84 425,84 425,98 401,98" fill="#e76f51" opacity=".32"/>
<circle cx="412" cy="90" r="7" fill="#2a9d8f"/><text x="430" y="82" font-family="sans-serif" font-size="16" fill="#176f65">punto lejano</text>
<text x="596" y="155" font-family="sans-serif" font-size="15" fill="#9a4f18">rayo dentro del margen</text>
<text x="596" y="176" font-family="sans-serif" font-size="15" fill="#9a4f18">de error de imagen</text>
<text x="60" y="110" font-family="sans-serif" font-size="16" fill="#34495e">Una incertidumbre angular similar</text>
<text x="60" y="133" font-family="sans-serif" font-size="16" fill="#34495e">produce más dispersión en Z</text>
<text x="60" y="156" font-family="sans-serif" font-size="16" fill="#34495e">cuando los rayos son casi paralelos.</text>
<line x1="62" y1="188" x2="100" y2="188" stroke="#1777b8" stroke-width="3"/><text x="110" y="194" font-family="sans-serif" font-size="14" fill="#34495e">rayo izquierda</text>
<line x1="62" y1="214" x2="100" y2="214" stroke="#e67e22" stroke-width="3"/><text x="110" y="220" font-family="sans-serif" font-size="14" fill="#34495e">rayo derecha</text>
<line x1="62" y1="240" x2="100" y2="240" stroke="#bd6415" stroke-width="2" stroke-dasharray="7,6"/><text x="110" y="246" font-family="sans-serif" font-size="14" fill="#34495e">correspondencia ± error</text>
<text x="450" y="510" text-anchor="middle" font-family="sans-serif" font-size="13" fill="#586779">Esquema cualitativo: la triangulación requiere correspondencia y geometría de cámara calibrada.</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    true_depth, disparity = make_reference()
    valid = disparity > 0
    q, p1, p2 = make_q()
    cases: list[tuple[str, np.ndarray, np.ndarray]] = [("ideal", disparity, q)]
    for amount in (0.25, 0.5, 1.0):
        measured = disparity.copy()
        measured[valid] += noise_map(amount)[valid]
        cases.append((f"ruido_disparidad_{amount:.2f}px", measured, q))
    q_focal, _, _ = make_q(focal_scale=1.01)
    q_baseline, _, _ = make_q(baseline_scale=0.99)
    q_both, _, _ = make_q(focal_scale=1.01, baseline_scale=1.01)
    cases.extend([("calibracion_focal_mas_1pct", disparity, q_focal),
                  ("calibracion_baseline_menos_1pct", disparity, q_baseline),
                  ("calibracion_f_y_B_mas_1pct", disparity, q_both)])
    rows = [summarize_case(label, d, q_case, true_depth, valid)
            for label, d, q_case in cases]
    write_csv(OUTPUT / "4_metricas_profundidad.csv", rows)

    dense_points = reproject(disparity, q, valid)
    cloud_count = write_ply(OUTPUT / "4_nube_inicial_python.ply", dense_points, valid)
    sparse = make_sparse_points(p1, p2)
    write_sparse_csv(OUTPUT / "4_puntos_triangulados.csv", sparse)
    draw_chart(rows, OUTPUT / "4_sensibilidad_profundidad.png")
    write_ray_diagram(OUTPUT / "4_rayos_incertidumbre.svg")

    dense_error = np.abs(dense_points[:, :, 2][valid] - true_depth[valid])
    sparse_max_error = max(row["error_3d_m"] for row in sparse)
    sparse_max_reprojection = max(row["error_reproyeccion_rms_px"] for row in sparse)
    print(f"OpenCV {cv2.__version__}; f={FX:.1f} px, B={BASELINE_M:.3f} m; "
          f"referencias válidas={int(valid.sum())}")
    print(f"Q/reprojectImageTo3D: error Z ideal medio={dense_error.mean():.3e} m; "
          f"nube PLY={cloud_count} puntos")
    print(f"triangulatePoints: error 3D máximo={sparse_max_error:.3e} m; "
          f"reproyección RMS máxima={sparse_max_reprojection:.3e} px")
    for row in rows:
        print(f"{row['caso']}: MAE Z={row['error_profundidad_medio_m']:.5f} m, "
              f"RMSE Z={row['error_profundidad_rmse_m']:.5f} m, "
              f"error relativo={row['error_relativo_medio_pct']:.3f}%")
    print(f"Resultados: {OUTPUT}")


if __name__ == "__main__":
    main()
