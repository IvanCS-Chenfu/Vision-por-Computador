#!/usr/bin/env python3
"""Calibra una camara con el tablero OpenCV y analiza vistas reservadas."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PATTERN = (9, 6)  # esquinas interiores: columnas, filas
SQUARE_SIZE = 1.0  # unidades de cuadrado; el tutorial no especifica la medida fisica
TRAIN_IMAGES = tuple(f"3_left{i:02d}.jpg" for i in range(1, 10))
VALIDATION_IMAGES = tuple(f"3_left{i:02d}.jpg" for i in range(11, 15))
DETECTION_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def object_grid() -> np.ndarray:
    grid = np.zeros((PATTERN[0] * PATTERN[1], 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_SIZE
    return grid


def detect_views(input_dir: Path) -> tuple[list[dict], tuple[int, int]]:
    views = []
    image_size = None
    for split, names in (("calibracion", TRAIN_IMAGES), ("validacion", VALIDATION_IMAGES)):
        for name in names:
            path = input_dir / name
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"No se pudo leer la imagen de entrada: {path}")
            size = (image.shape[1], image.shape[0])
            if image_size is None:
                image_size = size
            elif size != image_size:
                raise ValueError(f"Resolucion inconsistente en {name}: {size}, se esperaba {image_size}")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, PATTERN, DETECTION_FLAGS)
            if not found or corners is None:
                raise RuntimeError(f"No se detecto el tablero completo en {name}; no se omitira silenciosamente.")
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
            views.append({"name": name, "split": split, "image": image, "gray": gray, "corners": corners})
            print(f"{split:12s} {name}: {len(corners)} esquinas refinadas")
    return views, image_size


def write_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def calibrate(views: list[dict], image_size: tuple[int, int]):
    object_points = object_grid()
    training = [view for view in views if view["split"] == "calibracion"]
    val_views = [view for view in views if view["split"] == "validacion"]
    train_obj = [object_points.copy() for _ in training]
    train_img = [view["corners"] for view in training]
    rms, camera_matrix, distortion, train_rvecs, train_tvecs = cv2.calibrateCamera(
        train_obj, train_img, image_size, None, None
    )

    residual_rows = []
    view_rows = []
    per_view_pose = {}
    for view, rvec, tvec in zip(training, train_rvecs, train_tvecs):
        per_view_pose[view["name"]] = (rvec, tvec)
    for view in val_views:
        ok, rvec, tvec = cv2.solvePnP(object_points, view["corners"], camera_matrix, distortion)
        if not ok:
            raise RuntimeError(f"solvePnP no pudo estimar la pose de validacion para {view['name']}.")
        per_view_pose[view["name"]] = (rvec, tvec)

    zone_accumulator = defaultdict(list)
    for view in views:
        rvec, tvec = per_view_pose[view["name"]]
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, distortion)
        observed = view["corners"].reshape(-1, 2).astype(np.float64)
        projected = projected.reshape(-1, 2).astype(np.float64)
        vector = observed - projected
        errors = np.linalg.norm(vector, axis=1)
        for index, (obs, pred, delta, error) in enumerate(zip(observed, projected, vector, errors)):
            col = min(2, int(obs[0] * 3 / image_size[0]))
            row = min(2, int(obs[1] * 3 / image_size[1]))
            zone = f"r{row + 1}c{col + 1}"
            zone_accumulator[(view["split"], zone)].append(float(error))
            residual_rows.append({
                "grupo": view["split"], "imagen": view["name"], "esquina": index,
                "u_observado_px": f"{obs[0]:.9f}", "v_observado_px": f"{obs[1]:.9f}",
                "u_proyectado_px": f"{pred[0]:.9f}", "v_proyectado_px": f"{pred[1]:.9f}",
                "du_px": f"{delta[0]:.9f}", "dv_px": f"{delta[1]:.9f}",
                "error_px": f"{error:.9f}", "zona_3x3": zone,
            })
        view_rows.append({
            "grupo": view["split"], "imagen": view["name"], "esquinas": len(errors),
            "rms_px": f"{np.sqrt(np.mean(errors ** 2)):.9f}",
            "error_medio_px": f"{np.mean(errors):.9f}", "error_maximo_px": f"{np.max(errors):.9f}",
        })

    zone_rows = []
    for (split, zone), values in sorted(zone_accumulator.items()):
        values = np.asarray(values, dtype=np.float64)
        zone_rows.append({"grupo": split, "zona_3x3": zone, "esquinas": len(values),
                          "rms_px": f"{np.sqrt(np.mean(values ** 2)):.9f}",
                          "error_medio_px": f"{np.mean(values):.9f}"})

    out_rms = []
    for row in view_rows:
        if row["grupo"] == "calibracion":
            out_rms.extend(float(r["error_px"]) ** 2 for r in residual_rows if r["imagen"] == row["imagen"])
    measured_train_rms = float(np.sqrt(np.mean(out_rms)))
    return rms, camera_matrix, distortion, per_view_pose, residual_rows, view_rows, zone_rows, measured_train_rms


def save_calibration(path: Path, image_size: tuple[int, int], rms: float,
                     camera_matrix: np.ndarray, distortion: np.ndarray) -> None:
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    if not storage.isOpened():
        raise OSError(f"No se pudo escribir {path}")
    storage.write("camera_matrix", camera_matrix)
    storage.write("distortion_coefficients", distortion)
    storage.write("image_width", image_size[0])
    storage.write("image_height", image_size[1])
    storage.write("pattern_inner_corners", np.array(PATTERN, dtype=np.int32))
    storage.write("square_size_in_board_units", SQUARE_SIZE)
    storage.write("rms_calibracion_px", float(rms))
    storage.write("training_images", " ".join(TRAIN_IMAGES))
    storage.write("validation_images", " ".join(VALIDATION_IMAGES))
    storage.release()


def render_diagnostics(path: Path, views: list[dict], image_size: tuple[int, int], view_rows: list[dict]) -> None:
    width, height = image_size
    canvas = np.full((900, 1600, 3), (246, 248, 250), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Cobertura de calibracion y RMS de reproyeccion", (40, 50), font, 0.86,
                (32, 48, 65), 2, cv2.LINE_AA)
    # Corner coverage mapped onto a frame-sized panel.
    left, top, shown_w, shown_h = 40, 110, 700, 525
    cv2.rectangle(canvas, (left, top), (left + shown_w, top + shown_h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (left, top), (left + shown_w, top + shown_h), (105, 125, 145), 2)
    for i in (1, 2):
        cv2.line(canvas, (left + shown_w * i // 3, top), (left + shown_w * i // 3, top + shown_h),
                 (214, 221, 228), 1)
        cv2.line(canvas, (left, top + shown_h * i // 3), (left + shown_w, top + shown_h * i // 3),
                 (214, 221, 228), 1)
    train_color, val_color = (194, 112, 31), (45, 139, 59)
    for view in views:
        color = train_color if view["split"] == "calibracion" else val_color
        for point in view["corners"].reshape(-1, 2):
            x = left + int(point[0] * shown_w / width)
            y = top + int(point[1] * shown_h / height)
            cv2.circle(canvas, (x, y), 2, color, -1, cv2.LINE_AA)
    cv2.putText(canvas, "Vistas de calibracion", (left, 675), font, 0.52, train_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Vistas reservadas", (left + 260, 675), font, 0.52, val_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Esquinas observadas distribuidas sobre el sensor", (left, 715), font, 0.48,
                (75, 92, 110), 1, cv2.LINE_AA)

    # Per-view RMS bars, separated into training and validation.
    chart_left, chart_top, chart_w, chart_h = 810, 150, 730, 470
    cv2.rectangle(canvas, (chart_left - 20, 110), (chart_left + chart_w + 15, 635), (255, 255, 255), -1)
    cv2.rectangle(canvas, (chart_left - 20, 110), (chart_left + chart_w + 15, 635), (215, 222, 229), 2)
    cv2.putText(canvas, "RMS por vista (px)", (chart_left, 145), font, 0.58,
                (32, 48, 65), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Calibracion", (chart_left, 178), font, 0.38, train_color, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Validacion reservada", (chart_left + 140, 178), font, 0.38, val_color, 1, cv2.LINE_AA)
    max_rms = max(float(row["rms_px"]) for row in view_rows) * 1.25
    baseline = chart_top + chart_h
    cv2.line(canvas, (chart_left, baseline), (chart_left + chart_w, baseline), (95, 110, 125), 2)
    bar_gap = 10
    bar_w = (chart_w - bar_gap * (len(view_rows) - 1)) // len(view_rows)
    for i, row in enumerate(view_rows):
        value = float(row["rms_px"])
        bar_h = int(value / max_rms * (chart_h - 60))
        x0 = chart_left + i * (bar_w + bar_gap)
        color = train_color if row["grupo"] == "calibracion" else val_color
        cv2.rectangle(canvas, (x0, baseline - bar_h), (x0 + bar_w, baseline), color, -1)
        cv2.putText(canvas, f"{value:.2f}", (x0 - 4, baseline - bar_h - 9), font, 0.34,
                    (53, 65, 78), 1, cv2.LINE_AA)
        image_id = row["imagen"].replace("3_left", "").replace(".jpg", "")
        cv2.putText(canvas, image_id, (x0 + 1, baseline + 25), font, 0.32, (53, 65, 78), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RMS resume el modulo del residuo; conviene inspeccionar tambien su distribucion espacial.",
                (810, 700), font, 0.44, (75, 92, 110), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def render_correction(path: Path, view: dict, camera_matrix: np.ndarray, distortion: np.ndarray) -> None:
    image = view["image"]
    size = (image.shape[1], image.shape[0])
    new_matrix, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, distortion, size, 0.8, size)
    corrected = cv2.undistort(image, camera_matrix, distortion, None, new_matrix)
    original_view = image.copy()
    cv2.drawChessboardCorners(original_view, PATTERN, view["corners"], True)
    corrected_view = corrected.copy()
    cv2.putText(original_view, "esquinas observadas", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (15, 70, 230), 2, cv2.LINE_AA)
    cv2.putText(corrected_view, "corregida con K,D", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (15, 110, 40), 2, cv2.LINE_AA)
    panel_h, panel_w = 540, 720
    canvas = np.full((panel_h + 100, panel_w * 2 + 60, 3), (246, 248, 250), dtype=np.uint8)
    cv2.putText(canvas, "Correccion: misma vista reservada antes y despues del remapeo",
                (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (32, 48, 65), 1, cv2.LINE_AA)
    for panel, source in enumerate((original_view, corrected_view)):
        resized = cv2.resize(source, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        x0, y0 = 20 + panel * (panel_w + 20), 65
        canvas[y0:y0 + panel_h, x0:x0 + panel_w] = resized
    cv2.putText(canvas, f"ROI valido: x={roi[0]}, y={roi[1]}, w={roi[2]}, h={roi[3]}",
                (30, panel_h + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (75, 92, 110), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def render_capture_diagram(path: Path) -> None:
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 620" role="img" aria-labelledby="t d">
<title id="t">Cobertura de imágenes para calibración</title>
<desc id="d">Comparación de un patrón observado en varias posiciones, escalas e inclinaciones con capturas redundantes concentradas en el centro.</desc>
<defs><style>text{font-family:DejaVu Sans,sans-serif;fill:#25384b}.title{font-size:28px;font-weight:700}.head{font-size:21px;font-weight:700}.lab{font-size:15px}.small{font-size:13px;fill:#617286}.frame{fill:#fff;stroke:#71869b;stroke-width:2}.board{fill:#dce8f1;stroke:#326b92;stroke-width:2}.bad{fill:#f6e5dc;stroke:#aa5535;stroke-width:2}</style></defs>
<rect width="1200" height="620" fill="#f2f5f8"/><text x="40" y="48" class="title">Qué debe aportar el conjunto de vistas</text>
<rect x="35" y="80" width="545" height="480" rx="18" fill="#fff" stroke="#d5dee7" stroke-width="2"/>
<text x="62" y="120" class="head">Cobertura útil</text><text x="62" y="147" class="small">Mover e inclinar el tablero por el sensor y variar su tamaño aparente.</text>
<rect x="70" y="180" width="470" height="300" class="frame"/>
<path d="M70 280H540M70 380H540M226 180V480M383 180V480" stroke="#e1e7ed"/>
<g class="board"><polygon points="92,204 188,211 182,273 87,264"/><polygon points="374,202 451,194 459,251 380,260"/><polygon points="249,348 339,337 353,404 263,417"/><polygon points="101,407 177,397 182,451 108,460"/><polygon points="422,343 514,352 507,416 414,407"/></g>
<text x="79" y="510" class="lab">Esquinas + centro, distintas orientaciones y escalas</text><text x="79" y="535" class="small">Varias vistas semejantes no sustituyen esta diversidad.</text>
<rect x="620" y="80" width="545" height="480" rx="18" fill="#fff" stroke="#d5dee7" stroke-width="2"/>
<text x="648" y="120" class="head">Cobertura débil</text><text x="648" y="147" class="small">Tablero siempre pequeño, frontal y en la misma zona.</text>
<rect x="655" y="180" width="470" height="300" class="frame"/>
<path d="M655 280H1125M655 380H1125M811 180V480M968 180V480" stroke="#e1e7ed"/>
<g class="bad"><polygon points="823,284 956,284 956,375 823,375"/><polygon points="826,286 959,286 959,377 826,377"/><polygon points="820,282 953,282 953,373 820,373"/></g>
<text x="664" y="510" class="lab">Menos información para separar parámetros</text><text x="664" y="535" class="small">La distorsión periférica puede quedar pobremente observada.</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def run(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    views, image_size = detect_views(input_dir)
    (rms, camera_matrix, distortion, poses, residuals, view_rows,
     zone_rows, measured_train_rms) = calibrate(views, image_size)
    write_rows(output_dir / "3_residuos_esquinas.csv",
               ["grupo", "imagen", "esquina", "u_observado_px", "v_observado_px", "u_proyectado_px",
                "v_proyectado_px", "du_px", "dv_px", "error_px", "zona_3x3"], residuals)
    write_rows(output_dir / "3_residuos_por_vista.csv",
               ["grupo", "imagen", "esquinas", "rms_px", "error_medio_px", "error_maximo_px"], view_rows)
    write_rows(output_dir / "3_residuos_por_zona.csv",
               ["grupo", "zona_3x3", "esquinas", "rms_px", "error_medio_px"], zone_rows)
    save_calibration(output_dir / "3_calibracion.yaml", image_size, rms, camera_matrix, distortion)
    render_diagnostics(output_dir / "3_Cobertura_Y_Residuales.png", views, image_size, view_rows)
    validation_example = next(view for view in views if view["name"] == VALIDATION_IMAGES[-1])
    render_correction(output_dir / "3_Correccion_Distorsion.png", validation_example, camera_matrix, distortion)
    render_capture_diagram(output_dir / "3_Cobertura_De_Capturas.svg")

    validation_rows = [row for row in view_rows if row["grupo"] == "validacion"]
    validation_rms = np.sqrt(sum(float(row["rms_px"]) ** 2 * int(row["esquinas"])
                                 for row in validation_rows) /
                             sum(int(row["esquinas"]) for row in validation_rows))
    print(f"Calibracion: {len(TRAIN_IMAGES)} vistas; RMS OpenCV={rms:.6f} px; RMS reproyectado={measured_train_rms:.6f} px")
    print(f"Validacion reservada: {len(VALIDATION_IMAGES)} vistas; RMS ponderado por esquinas={validation_rms:.6f} px")
    print("K (px):\n", camera_matrix)
    print("Distorsion [k1,k2,p1,p2,k3,...]:", distortion.ravel())
    print(f"Salidas: parametros YAML, tres CSV, dos PNG y un SVG en {output_dir}")


def default_paths() -> tuple[Path, Path]:
    script = Path(__file__).resolve()
    public_root = script.parents[2]
    public_assets = public_root / "assets" / "09_transformaciones_geometricas"
    if public_assets.is_dir():
        return public_assets, public_assets
    section_dir = script.parents[0]
    theme_root = script.parents[2]
    return section_dir, theme_root / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_input, default_output = default_paths()
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
