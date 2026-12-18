#!/usr/bin/env python3
"""Calibra y rectifica un par estéreo sintético con esquinas conocidas."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 640, 480
BOARD = (7, 6)  # esquinas interiores
SQUARE_M = 0.026
VIEW_COUNT = 18
SAMPLE_VIEW = 6
K1 = np.array([[710.0, 0.0, 319.5], [0.0, 715.0, 239.5], [0.0, 0.0, 1.0]])
K2 = np.array([[728.0, 0.0, 321.0], [0.0, 722.0, 238.0], [0.0, 0.0, 1.0]])
D1 = np.zeros(5, dtype=np.float64)
D2 = np.zeros(5, dtype=np.float64)
R_STEREO, _ = cv2.Rodrigues(np.array([0.006, -0.018, 0.025], dtype=np.float64))
T_STEREO = np.array([-0.120, 0.004, 0.002], dtype=np.float64)
SCRIPT = Path(__file__).resolve()
if SCRIPT.parent.name == "python" and SCRIPT.parent.parent.name == "19_estereo":
    OUTPUT = SCRIPT.parents[2] / "assets" / "19_estereo"
else:
    OUTPUT = SCRIPT.parents[2] / "Figuras" / "8_Geometria_Multivista_Estereo_Y_Profundidad"


def board_object_points() -> np.ndarray:
    points = np.zeros((BOARD[0] * BOARD[1], 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_M
    return points


def pose_for_view(index: int) -> tuple[np.ndarray, np.ndarray]:
    angle = float(index)
    rotation, _ = cv2.Rodrigues(np.array([
        0.28 * np.sin(0.55 * angle),
        0.30 * np.sin(0.81 * angle + 0.4),
        0.12 * np.cos(0.47 * angle),
    ], dtype=np.float64))
    translation = np.array([
        -0.100 + 0.025 * (index % 9),
        -0.060 + 0.030 * (index % 5),
        0.68 + 0.055 * (index % 6),
    ], dtype=np.float64)
    return rotation, translation


def render_board(camera_matrix: np.ndarray, rotation: np.ndarray,
                 translation: np.ndarray) -> np.ndarray:
    squares_x, squares_y = BOARD[0] + 1, BOARD[1] + 1
    square_px = 32
    board = np.full((squares_y * square_px, squares_x * square_px), 245,
                    dtype=np.uint8)
    for row in range(squares_y):
        for col in range(squares_x):
            if (row + col) % 2 == 0:
                board[row * square_px:(row + 1) * square_px,
                      col * square_px:(col + 1) * square_px] = 18

    outer = np.array([[-1, -1, 0], [BOARD[0], -1, 0],
                      [BOARD[0], BOARD[1], 0], [-1, BOARD[1], 0]], dtype=np.float64)
    outer *= SQUARE_M
    projected, _ = cv2.projectPoints(outer, cv2.Rodrigues(rotation)[0],
                                     translation, camera_matrix, None)
    source = np.array([[0, 0], [board.shape[1] - 1, 0],
                       [board.shape[1] - 1, board.shape[0] - 1],
                       [0, board.shape[0] - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, projected.reshape(-1, 2).astype(np.float32))
    canvas = np.full((HEIGHT, WIDTH), 185, dtype=np.uint8)
    warped = cv2.warpPerspective(board, transform, (WIDTH, HEIGHT),
                                  flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(board, 255), transform, (WIDTH, HEIGHT),
                               flags=cv2.INTER_NEAREST, borderValue=0)
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def make_dataset() -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray],
                            list[np.ndarray], list[np.ndarray]]:
    images_left, images_right = [], []
    object_views, points_left, points_right = [], [], []
    object_template = board_object_points()
    for index in range(VIEW_COUNT):
        rotation_board, translation_board = pose_for_view(index)
        image_left = render_board(K1, rotation_board, translation_board)
        rotation_right = R_STEREO @ rotation_board
        translation_right = R_STEREO @ translation_board + T_STEREO
        image_right = render_board(K2, rotation_right, translation_right)
        found_left, corners_left = cv2.findChessboardCorners(
            image_left, BOARD, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        found_right, corners_right = cv2.findChessboardCorners(
            image_right, BOARD, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found_left or not found_right:
            raise RuntimeError(f"No se detectó el tablero sincronizado de la pose {index}")
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
        corners_left = cv2.cornerSubPix(image_left, corners_left, (5, 5), (-1, -1), criteria)
        corners_right = cv2.cornerSubPix(image_right, corners_right, (5, 5), (-1, -1), criteria)
        images_left.append(image_left)
        images_right.append(image_right)
        object_views.append(object_template.copy())
        points_left.append(corners_left)
        points_right.append(corners_right)
    return images_left, images_right, object_views, points_left, points_right


def percentile(values: np.ndarray, fraction: float) -> float:
    return float(np.percentile(values, fraction * 100)) if values.size else float("nan")


def residuals_y(left: list[np.ndarray], right: list[np.ndarray],
                k_left: np.ndarray, d_left: np.ndarray, k_right: np.ndarray,
                d_right: np.ndarray, r_left: np.ndarray, r_right: np.ndarray,
                p_left: np.ndarray, p_right: np.ndarray,
                offset: int = 0) -> np.ndarray:
    values = []
    for index in range(len(left)):
        other = (index + offset) % len(right)
        rect_left = cv2.undistortPoints(left[index], k_left, d_left, R=r_left, P=p_left)
        rect_right = cv2.undistortPoints(right[other], k_right, d_right, R=r_right, P=p_right)
        values.extend(np.abs(rect_left[:, 0, 1] - rect_right[:, 0, 1]))
    return np.asarray(values, dtype=np.float64)


def roi_intersection_percent(roi1: tuple[int, int, int, int],
                             roi2: tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = roi1
    x2, y2, w2, h2 = roi2
    x0, y0 = max(x1, x2), max(y1, y2)
    x_end, y_end = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    area = max(0, x_end - x0) * max(0, y_end - y0)
    return 100.0 * area / (WIDTH * HEIGHT)


def draw_roi(image: np.ndarray, roi: tuple[int, int, int, int], x_offset: int) -> None:
    x, y, width, height = roi
    cv2.rectangle(image, (x + x_offset, y), (x + x_offset + width, y + height),
                  (40, 170, 65), 2)


def pair_panel(left: np.ndarray, right: np.ndarray, points_left: np.ndarray,
               points_right: np.ndarray, title: str,
               rois: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None
               ) -> np.ndarray:
    left_color = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    right_color = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    panel = cv2.hconcat((left_color, right_color))
    cv2.rectangle(panel, (0, 0), (2 * WIDTH - 1, 42), (250, 250, 250), cv2.FILLED)
    cv2.putText(panel, title, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, .7,
                (20, 20, 20), 2, cv2.LINE_AA)
    for y in range(60, HEIGHT, 60):
        cv2.line(panel, (0, y), (2 * WIDTH - 1, y), (185, 185, 185), 1)
    selected = np.linspace(0, len(points_left) - 1, 12, dtype=int)
    for index in selected:
        x1, y1 = np.round(points_left[index, 0]).astype(int)
        x2, y2 = np.round(points_right[index, 0]).astype(int)
        cv2.line(panel, (x1, y1), (WIDTH + x2, y2), (25, 115, 220), 1, cv2.LINE_AA)
        cv2.circle(panel, (x1, y1), 4, (45, 80, 225), -1, cv2.LINE_AA)
        cv2.circle(panel, (WIDTH + x2, y2), 4, (45, 80, 225), -1, cv2.LINE_AA)
    if rois is not None:
        draw_roi(panel, rois[0], 0)
        draw_roi(panel, rois[1], WIDTH)
    return panel


def metric_chart(raw: np.ndarray, rectified: np.ndarray, asynchronous: np.ndarray) -> np.ndarray:
    chart = np.full((250, 2 * WIDTH, 3), 250, dtype=np.uint8)
    left, top, width, height = 75, 35, 760, 165
    maximum = max(5.0, float(np.percentile(raw, 90)) * 1.15)
    cv2.putText(chart, "Residuo vertical de esquinas sincronizadas |y1-y2| (px)", (18, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .58, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.line(chart, (left, top), (left, top + height), (50, 50, 50), 1)
    cv2.line(chart, (left, top + height), (left + width, top + height), (50, 50, 50), 1)
    for tick in range(0, int(np.ceil(maximum)) + 1, 5):
        y = top + height - int(tick / maximum * height)
        cv2.line(chart, (left, y), (left + width, y), (215, 215, 215), 1)
        cv2.putText(chart, str(tick), (40, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    .38, (70, 70, 70), 1, cv2.LINE_AA)
    groups = [("Antes de rectificar", raw, (130, 130, 130)),
              ("Despues de rectificar", rectified, (70, 155, 65))]
    centers = [left + 180, left + 490]
    for (label, values, color), center in zip(groups, centers):
        median = percentile(values, .5)
        p90 = percentile(values, .9)
        for offset, value, shade in [(-18, median, color), (18, p90, (30, 55, 215))]:
            bar_height = int(min(value, maximum) / maximum * height)
            cv2.rectangle(chart, (center + offset - 10, top + height - bar_height),
                          (center + offset + 10, top + height), shade, -1)
        cv2.putText(chart, label, (center - 95, top + height + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(chart, "mediana", (left + 700, top + 60), cv2.FONT_HERSHEY_SIMPLEX,
                .45, (70, 70, 70), 1, cv2.LINE_AA)
    cv2.rectangle(chart, (left + 680, top + 47), (left + 694, top + 61), (70, 155, 65), -1)
    cv2.putText(chart, "p90", (left + 700, top + 92), cv2.FONT_HERSHEY_SIMPLEX,
                .45, (70, 70, 70), 1, cv2.LINE_AA)
    cv2.rectangle(chart, (left + 680, top + 79), (left + 694, top + 93), (30, 55, 215), -1)
    cv2.putText(chart, f"Desfase de una pose: p90={percentile(asynchronous, .9):.1f} px.",
                (left + 700, top + 135), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (70, 70, 70), 1, cv2.LINE_AA)
    return chart


def write_metrics(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["medicion", "pares_de_esquinas", "baseline_real_mm", "baseline_estimado_mm",
              "roi_comun_pct_imagen", "rms_mono_camara_1_px", "rms_mono_camara_2_px",
              "rms_estereo_px", "residuo_vertical_mediana_px", "residuo_vertical_p90_px"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path) -> list[dict[str, str]]:
    output.mkdir(parents=True, exist_ok=True)
    images_left, images_right, object_views, points_left, points_right = make_dataset()
    size = (WIDTH, HEIGHT)
    fixed_zero_distortion = (cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 |
                             cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 |
                             cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6)
    mono1 = cv2.calibrateCamera(object_views, points_left, size, None, None,
                                flags=fixed_zero_distortion)
    mono2 = cv2.calibrateCamera(object_views, points_right, size, None, None,
                                flags=fixed_zero_distortion)
    rms1, camera1, dist1 = mono1[:3]
    rms2, camera2, dist2 = mono2[:3]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-8)
    stereo = cv2.stereoCalibrate(object_views, points_left, points_right,
                                 camera1, dist1, camera2, dist2, size,
                                 flags=cv2.CALIB_FIX_INTRINSIC, criteria=criteria)
    stereo_rms, camera1, dist1, camera2, dist2, rotation, translation, _, _ = stereo
    baseline_real = float(np.linalg.norm(T_STEREO) * 1000)
    baseline_estimated = float(np.linalg.norm(translation) * 1000)
    rectification = cv2.stereoRectify(camera1, dist1, camera2, dist2, size,
                                      rotation, translation,
                                      flags=cv2.CALIB_ZERO_DISPARITY, alpha=1.0,
                                      newImageSize=size)
    r1, r2, p1, p2, _, roi1, roi2 = rectification
    map1x, map1y = cv2.initUndistortRectifyMap(camera1, dist1, r1, p1, size, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(camera2, dist2, r2, p2, size, cv2.CV_32FC1)
    rect_left = cv2.remap(images_left[SAMPLE_VIEW], map1x, map1y, cv2.INTER_LINEAR)
    rect_right = cv2.remap(images_right[SAMPLE_VIEW], map2x, map2y, cv2.INTER_LINEAR)
    rect_points_left = cv2.undistortPoints(points_left[SAMPLE_VIEW], camera1, dist1, R=r1, P=p1)
    rect_points_right = cv2.undistortPoints(points_right[SAMPLE_VIEW], camera2, dist2, R=r2, P=p2)
    raw_vertical = np.concatenate([
        np.abs(left[:, 0, 1] - right[:, 0, 1]) for left, right in zip(points_left, points_right)
    ])
    rectified_vertical = residuals_y(points_left, points_right, camera1, dist1,
                                     camera2, dist2, r1, r2, p1, p2)
    asynchronous_vertical = residuals_y(points_left, points_right, camera1, dist1,
                                        camera2, dist2, r1, r2, p1, p2, offset=1)
    roi1_tuple = tuple(map(int, roi1))
    roi2_tuple = tuple(map(int, roi2))
    common_roi = roi_intersection_percent(roi1_tuple, roi2_tuple)

    rows = []
    for label, values in [("sincro_sin_rectificar_descriptivo", raw_vertical),
                          ("sincro_rectificado", rectified_vertical),
                          ("desfase_una_pose_rectificado", asynchronous_vertical)]:
        rows.append({
            "medicion": label,
            "pares_de_esquinas": str(len(values)),
            "baseline_real_mm": f"{baseline_real:.4f}",
            "baseline_estimado_mm": f"{baseline_estimated:.4f}",
            "roi_comun_pct_imagen": f"{common_roi:.2f}",
            "rms_mono_camara_1_px": f"{rms1:.6f}",
            "rms_mono_camara_2_px": f"{rms2:.6f}",
            "rms_estereo_px": f"{stereo_rms:.6f}",
            "residuo_vertical_mediana_px": f"{percentile(values, .5):.6f}",
            "residuo_vertical_p90_px": f"{percentile(values, .9):.6f}",
        })
    write_metrics(output / "2_metricas_calibracion_estereo.csv", rows)
    raw_panel = pair_panel(images_left[SAMPLE_VIEW], images_right[SAMPLE_VIEW],
                           points_left[SAMPLE_VIEW], points_right[SAMPLE_VIEW],
                           "Sin rectificar: C1 a la izquierda, C2 a la derecha")
    rectified_panel = pair_panel(rect_left, rect_right, rect_points_left, rect_points_right,
                                 "Rectificado: C1 a la izquierda, C2 a la derecha; ROI valida en verde",
                                 (roi1_tuple, roi2_tuple))
    figure = cv2.vconcat((raw_panel, rectified_panel,
                          metric_chart(raw_vertical, rectified_vertical,
                                       asynchronous_vertical)))
    cv2.imwrite(str(output / "2_calibracion_rectificacion.png"), figure)
    print(f"Poses: {VIEW_COUNT} | esquinas por pose: {BOARD[0] * BOARD[1]} | salida: {output.resolve()}")
    print(f"RMS mono: {rms1:.4f}/{rms2:.4f} px | RMS estéreo: {stereo_rms:.4f} px")
    print(f"Baseline real/estimada: {baseline_real:.2f}/{baseline_estimated:.2f} mm | ROI común: {common_roi:.1f} %")
    for row in rows:
        print(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    run(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
