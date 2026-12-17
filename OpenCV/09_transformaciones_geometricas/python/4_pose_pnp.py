#!/usr/bin/env python3
"""Estima pose PnP y compara el ajuste ordinario con RANSAC en datos sintéticos."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

SEED = 20261217
IMAGE_SIZE = (640, 480)
NOISE_SIGMA_PX = 0.45
OUTLIER_COUNT = 12
RANSAC_THRESHOLD_PX = 2.0


def object_points() -> np.ndarray:
    """Puntos de rejilla en tres caras de un bloque, para tener geometría no coplanar."""
    points = set()
    for y in np.linspace(0.0, 0.8, 5):
        for x in np.linspace(0.0, 1.2, 6):
            points.add((round(float(x), 6), round(float(y), 6), 0.0))
    for z in np.linspace(0.0, 0.6, 4):
        for x in np.linspace(0.0, 1.2, 6):
            points.add((round(float(x), 6), 0.0, round(float(z), 6)))
    for z in np.linspace(0.0, 0.6, 4):
        for y in np.linspace(0.0, 0.8, 5):
            points.add((0.0, round(float(y), 6), round(float(z), 6)))
    return np.asarray(sorted(points), dtype=np.float32)


def camera_from_yaml(path: Path) -> tuple[np.ndarray, np.ndarray]:
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise FileNotFoundError(f"No se pudo abrir la calibración de 5.3: {path}")
    matrix = storage.getNode("camera_matrix").mat()
    distortion = storage.getNode("distortion_coefficients").mat()
    width = int(storage.getNode("image_width").real())
    height = int(storage.getNode("image_height").real())
    storage.release()
    if matrix is None or distortion is None:
        raise ValueError(f"El YAML no contiene K y D: {path}")
    if (width, height) != IMAGE_SIZE:
        raise ValueError(f"La escena requiere {IMAGE_SIZE}, calibración declara {(width, height)}")
    return matrix.astype(np.float64), distortion.astype(np.float64)


def rotation_error_degrees(estimated: np.ndarray, truth: np.ndarray) -> float:
    relative, _ = cv2.Rodrigues(estimated)
    true_matrix, _ = cv2.Rodrigues(truth)
    delta = relative @ true_matrix.T
    cosine = np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def pose_metrics(rvec: np.ndarray, tvec: np.ndarray, rvec_true: np.ndarray,
                 tvec_true: np.ndarray, object_xyz: np.ndarray, observed: np.ndarray,
                 correct_indices: np.ndarray, inlier_indices: np.ndarray | None, matrix: np.ndarray,
                 distortion: np.ndarray) -> dict:
    projected, _ = cv2.projectPoints(object_xyz, rvec, tvec, matrix, distortion)
    residuals = np.linalg.norm(observed.reshape(-1, 2) - projected.reshape(-1, 2), axis=1)
    translation_error = float(np.linalg.norm(tvec.reshape(3) - tvec_true.reshape(3)))
    return {
        "error_rotacion_grados": rotation_error_degrees(rvec, rvec_true),
        "error_traslacion_unidades": translation_error,
        "rmse_observaciones_px": float(np.sqrt(np.mean(residuals ** 2))),
        "rmse_correspondencias_correctas_px": float(np.sqrt(np.mean(residuals[correct_indices] ** 2))),
        "rmse_inliers_px": float(np.sqrt(np.mean(residuals[inlier_indices] ** 2))) if inlier_indices is not None else "",
        "inliers": int(len(inlier_indices)) if inlier_indices is not None else "",
    }


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_cross(image: np.ndarray, center: tuple[int, int], color: tuple[int, int, int], size: int = 6) -> None:
    cv2.line(image, (center[0] - size, center[1] - size), (center[0] + size, center[1] + size), color, 2, cv2.LINE_AA)
    cv2.line(image, (center[0] - size, center[1] + size), (center[0] + size, center[1] - size), color, 2, cv2.LINE_AA)


def render_results(path: Path, object_xyz: np.ndarray, true_pixels: np.ndarray, observed: np.ndarray,
                   outlier_indices: set[int], matrix: np.ndarray, distortion: np.ndarray,
                   rvec_true: np.ndarray, tvec_true: np.ndarray, rvec_robust: np.ndarray,
                   tvec_robust: np.ndarray, normal: dict, robust: dict) -> None:
    canvas = np.full((800, 1480, 3), (246, 248, 250), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Pose PnP: correspondencias correctas y atipicas", (35, 48), font, 0.9,
                (32, 48, 65), 2, cv2.LINE_AA)
    x0, y0 = 35, 100
    panel = np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), (255, 255, 255), dtype=np.uint8)
    for point in true_pixels.reshape(-1, 2):
        cv2.circle(panel, tuple(np.rint(point).astype(int)), 2, (180, 188, 198), -1, cv2.LINE_AA)
    for index, point in enumerate(observed.reshape(-1, 2)):
        location = tuple(np.rint(point).astype(int))
        if index in outlier_indices:
            draw_cross(panel, location, (45, 54, 220), 7)
        else:
            cv2.circle(panel, location, 4, (205, 112, 30), -1, cv2.LINE_AA)
    axis = np.float32(((0, 0, 0), (0.42, 0, 0), (0, 0.42, 0), (0, 0, 0.42)))
    for rvec, tvec, color, thickness in (
        (rvec_true, tvec_true, (48, 145, 55), 2),
        (rvec_robust, tvec_robust, (190, 80, 20), 3),
    ):
        axis_pixels, _ = cv2.projectPoints(axis, rvec, tvec, matrix, distortion)
        coords = np.rint(axis_pixels.reshape(-1, 2)).astype(int)
        for endpoint in coords[1:]:
            cv2.line(panel, tuple(coords[0]), tuple(endpoint), color, thickness, cv2.LINE_AA)
    cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + IMAGE_SIZE[0], y0 + IMAGE_SIZE[1]), (115, 130, 145), 2)
    canvas[y0:y0 + IMAGE_SIZE[1], x0:x0 + IMAGE_SIZE[0]] = panel
    cv2.putText(canvas, "Cruces grises: proyección ideal | puntos naranja: observaciones inlier", (x0, 620), font,
                0.44, (65, 80, 95), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Cruces rojas: correspondencias erróneas | ejes: pose real (verde), PnP-RANSAC (azul)",
                (x0, 650), font, 0.42, (65, 80, 95), 1, cv2.LINE_AA)

    right = 735
    cv2.putText(canvas, "Datos controlados", (right, 122), font, 0.68, (32, 48, 65), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{len(object_xyz)} puntos 3D, ruido sigma={NOISE_SIGMA_PX:.2f} px, {OUTLIER_COUNT} outliers",
                (right, 158), font, 0.43, (65, 80, 95), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Metrica", (right, 220), font, 0.45, (70, 85, 100), 1, cv2.LINE_AA)
    cv2.putText(canvas, "PnP", (right + 280, 220), font, 0.45, (180, 90, 25), 1, cv2.LINE_AA)
    cv2.putText(canvas, "PnP-RANSAC", (right + 405, 220), font, 0.45, (35, 125, 55), 1, cv2.LINE_AA)
    metrics = [
        ("Error de rotacion (grados)", "error_rotacion_grados", 4),
        ("Error de traslacion (u.)", "error_traslacion_unidades", 5),
        ("RMSE en pares correctos (px)", "rmse_correspondencias_correctas_px", 4),
        ("Inliers que recupero RANSAC", "inliers", 0),
    ]
    for i, (label, key, precision) in enumerate(metrics):
        y = 266 + i * 58
        cv2.putText(canvas, label, (right, y), font, 0.43, (55, 70, 85), 1, cv2.LINE_AA)
        a, b = normal[key], robust[key]
        if precision:
            a, b = f"{a:.{precision}f}", f"{b:.{precision}f}"
        else:
            a, b = (str(a) if a != "" else "-"), (str(b) if b != "" else "-")
        cv2.putText(canvas, str(a), (right + 280, y), font, 0.43, (180, 90, 25), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(b), (right + 405, y), font, 0.43, (35, 125, 55), 1, cv2.LINE_AA)
    cv2.putText(canvas, "PnP estima una pose respecto al marco del objeto.", (right, 560), font, 0.47,
                (60, 75, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RANSAC intenta excluir observaciones incompatibles;", (right, 590), font, 0.42,
                (60, 75, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, "no corrige una mala calibración o un modelo inadecuado.", (right, 618), font, 0.42,
                (60, 75, 90), 1, cv2.LINE_AA)
    cv2.putText(canvas, "La escena y las metricas son sinteticas y deterministas.", (right, 680), font, 0.42,
                (85, 100, 115), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def render_pose_diagram(path: Path) -> None:
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 480" role="img" aria-labelledby="t d">
<title id="t">Pose de una vista, odometría y SLAM</title>
<desc id="d">La pose relaciona una cámara y un marco conocido en una vista; la odometría relaciona poses en el tiempo; SLAM estima trayectoria y mapa conjuntamente.</desc>
<defs><style>text{font-family:DejaVu Sans,sans-serif;fill:#25384b}.title{font-size:27px;font-weight:700}.head{font-size:21px;font-weight:700}.lab{font-size:15px}.small{font-size:13px;fill:#617286}.box{fill:#fff;stroke:#d2dce6;stroke-width:2}.obj{fill:#dce8f1;stroke:#326b92;stroke-width:2}.cam{fill:#f4dfbe;stroke:#b36b20;stroke-width:2}</style><marker id="a" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#617286"/></marker></defs>
<rect width="1200" height="480" fill="#f2f5f8"/><text x="38" y="45" class="title">Tres problemas geométricos relacionados, pero distintos</text>
<g transform="translate(30 78)"><rect width="355" height="350" rx="16" class="box"/><text x="22" y="42" class="head">Pose PnP · una vista</text><rect x="48" y="112" width="85" height="85" class="obj"/><path d="M67 112V197M88 112V197M110 112V197M48 133H133M48 155H133M48 176H133" stroke="#9bb1c4"/><text x="49" y="220" class="small">marco 3D conocido</text><path d="M270 142l38 22-38 22-38-22z" class="cam"/><circle cx="270" cy="164" r="7" fill="#b36b20"/><path d="M133 154L226 162" stroke="#617286" stroke-width="2" marker-end="url(#a)"/><text x="44" y="276" class="lab">Correspondencias 3D ↔ píxel</text><text x="44" y="303" class="small">estima objeto → cámara, con K y D</text></g>
<g transform="translate(422 78)"><rect width="355" height="350" rx="16" class="box"/><text x="22" y="42" class="head">Odometría · movimiento</text><path d="M58 208Q160 92 286 193" fill="none" stroke="#7492aa" stroke-width="3" marker-end="url(#a)"/><path d="M84 190l25 13-25 13-25-13zM174 127l25 13-25 13-25-13zM273 177l25 13-25 13-25-13z" class="cam"/><text x="44" y="276" class="lab">Compara vistas sucesivas</text><text x="44" y="303" class="small">acumula desplazamientos; deriva posible</text></g>
<g transform="translate(814 78)"><rect width="355" height="350" rx="16" class="box"/><text x="22" y="42" class="head">SLAM · trayectoria + mapa</text><path d="M52 208Q140 94 283 186" fill="none" stroke="#7492aa" stroke-width="3"/><g fill="#326b92"><circle cx="82" cy="169" r="5"/><circle cx="120" cy="137" r="5"/><circle cx="165" cy="130" r="5"/><circle cx="208" cy="146" r="5"/><circle cx="257" cy="178" r="5"/><circle cx="110" cy="211" r="5"/><circle cx="230" cy="218" r="5"/></g><path d="M52 208Q283 186 52 208" stroke="#b36b20" stroke-dasharray="6 5" fill="none"/><text x="44" y="276" class="lab">Estima poses y estructura</text><text x="44" y="303" class="small">reutiliza observaciones y cierre de bucles</text></g>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def run(calibration_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix, distortion = camera_from_yaml(calibration_path)
    points = object_points()
    rvec_true = np.array((0.12, -0.16, 0.06), dtype=np.float64).reshape(3, 1)
    tvec_true = np.array((-0.60, -0.40, 3.80), dtype=np.float64).reshape(3, 1)
    ideal, _ = cv2.projectPoints(points, rvec_true, tvec_true, matrix, distortion)
    ideal = ideal.reshape(-1, 2)
    rng = np.random.default_rng(SEED)
    observed = ideal + rng.normal(0.0, NOISE_SIGMA_PX, ideal.shape)
    outlier_indices = set(rng.choice(len(points), OUTLIER_COUNT, replace=False).tolist())
    for index in outlier_indices:
        observed[index] = (rng.uniform(12, IMAGE_SIZE[0] - 12), rng.uniform(12, IMAGE_SIZE[1] - 12))
    points32 = points.astype(np.float32)
    observed32 = observed.astype(np.float32).reshape(-1, 1, 2)
    cv2.setRNGSeed(SEED)

    ok, rvec_all, tvec_all = cv2.solvePnP(points32, observed32, matrix, distortion,
                                           flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        raise RuntimeError("solvePnP no obtuvo una pose ordinaria")
    inlier_indices_arr = np.empty((0, 1), dtype=np.int32)
    ok, rvec_robust, tvec_robust, inlier_indices_arr = cv2.solvePnPRansac(
        points32, observed32, matrix, distortion, iterationsCount=300,
        reprojectionError=RANSAC_THRESHOLD_PX, confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inlier_indices_arr is None or len(inlier_indices_arr) < 30:
        raise RuntimeError("solvePnPRansac no encontró suficientes inliers")
    inlier_indices_arr = inlier_indices_arr.reshape(-1)
    inliers = points32[inlier_indices_arr]
    inlier_pixels = observed32[inlier_indices_arr]
    ok, rvec_robust, tvec_robust = cv2.solvePnP(
        inliers, inlier_pixels, matrix, distortion, rvec_robust, tvec_robust,
        True, cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("El refinamiento de la pose robusta falló")
    correct_indices = np.array(sorted(set(range(len(points))) - outlier_indices), dtype=np.int32)
    normal = pose_metrics(rvec_all, tvec_all, rvec_true, tvec_true, points32, observed32,
                          correct_indices, None, matrix, distortion)
    robust = pose_metrics(rvec_robust, tvec_robust, rvec_true, tvec_true, points32, observed32,
                          correct_indices, inlier_indices_arr, matrix, distortion)
    if robust["error_rotacion_grados"] >= 2.0 or robust["error_traslacion_unidades"] >= 0.12:
        raise AssertionError(f"Pose robusta fuera de tolerancia: {robust}")
    if robust["error_rotacion_grados"] >= normal["error_rotacion_grados"]:
        raise AssertionError("RANSAC no mejoró el error de orientación en la escena fijada")

    summary_rows = []
    for name, result in (("PnP", normal), ("PnP-RANSAC-refinado", robust)):
        summary_rows.append({"metodo": name, **{key: f"{value:.9f}" if isinstance(value, float) else value
                                                 for key, value in result.items()}})
    write_csv(output_dir / "4_metricas_pose.csv",
              ["metodo", "error_rotacion_grados", "error_traslacion_unidades",
               "rmse_observaciones_px", "rmse_correspondencias_correctas_px", "rmse_inliers_px", "inliers"], summary_rows)

    projected_all, _ = cv2.projectPoints(points32, rvec_all, tvec_all, matrix, distortion)
    projected_robust, _ = cv2.projectPoints(points32, rvec_robust, tvec_robust, matrix, distortion)
    point_rows = []
    for i, (xyz, ideal_xy, obs_xy, pred_all, pred_robust) in enumerate(zip(
            points, ideal, observed, projected_all.reshape(-1, 2), projected_robust.reshape(-1, 2))):
        point_rows.append({
            "punto": i, "X_objeto": f"{xyz[0]:.6f}", "Y_objeto": f"{xyz[1]:.6f}", "Z_objeto": f"{xyz[2]:.6f}",
            "u_ideal_px": f"{ideal_xy[0]:.6f}", "v_ideal_px": f"{ideal_xy[1]:.6f}",
            "u_observado_px": f"{obs_xy[0]:.6f}", "v_observado_px": f"{obs_xy[1]:.6f}",
            "outlier_inyectado": int(i in outlier_indices), "inlier_ransac": int(i in set(inlier_indices_arr.tolist())),
            "error_pnp_px": f"{np.linalg.norm(obs_xy - pred_all):.6f}",
            "error_ransac_px": f"{np.linalg.norm(obs_xy - pred_robust):.6f}",
        })
    write_csv(output_dir / "4_correspondencias_y_reproyeccion.csv", list(point_rows[0]), point_rows)
    write_csv(output_dir / "4_pose_estimada.csv",
              ["metodo", "rvec_x_rad", "rvec_y_rad", "rvec_z_rad", "tvec_x_unidades", "tvec_y_unidades", "tvec_z_unidades"],
              [
                  {"metodo": "ground_truth", "rvec_x_rad": rvec_true[0, 0], "rvec_y_rad": rvec_true[1, 0],
                   "rvec_z_rad": rvec_true[2, 0], "tvec_x_unidades": tvec_true[0, 0],
                   "tvec_y_unidades": tvec_true[1, 0], "tvec_z_unidades": tvec_true[2, 0]},
                  *[{"metodo": name, "rvec_x_rad": float(rvec[0, 0]), "rvec_y_rad": float(rvec[1, 0]),
                     "rvec_z_rad": float(rvec[2, 0]), "tvec_x_unidades": float(tvec[0, 0]),
                     "tvec_y_unidades": float(tvec[1, 0]), "tvec_z_unidades": float(tvec[2, 0])}
                    for name, rvec, tvec in (("PnP", rvec_all, tvec_all), ("PnP-RANSAC-refinado", rvec_robust, tvec_robust))],
              ])
    render_results(output_dir / "4_Pose_PnP_Resultados.png", points32, ideal, observed, outlier_indices,
                   matrix, distortion, rvec_true, tvec_true, rvec_robust, tvec_robust, normal, robust)
    render_pose_diagram(output_dir / "4_Pose_Odometria_SLAM.svg")

    print(f"OpenCV {cv2.__version__}; {len(points)} correspondencias; {OUTLIER_COUNT} outliers inyectados")
    print(f"PnP: rotacion={normal['error_rotacion_grados']:.4f} grados; "
          f"traslacion={normal['error_traslacion_unidades']:.5f}; RMSE={normal['rmse_observaciones_px']:.4f} px")
    print(f"PnP-RANSAC refinado: {robust['inliers']} inliers; "
          f"rotacion={robust['error_rotacion_grados']:.4f} grados; "
          f"traslacion={robust['error_traslacion_unidades']:.5f}; "
          f"RMSE inliers={robust['rmse_inliers_px']:.4f} px")
    print(f"Resultados en {output_dir}")


def default_paths() -> tuple[Path, Path]:
    script = Path(__file__).resolve()
    public_root = script.parents[2]
    public_assets = public_root / "assets" / "09_transformaciones_geometricas"
    if public_assets.is_dir():
        return public_assets / "3_calibracion.yaml", public_assets
    theme_root = script.parents[2]
    return theme_root / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones" / "3_calibracion.yaml", theme_root / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones"


def main() -> None:
    default_calibration, default_output = default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=default_calibration,
                        help="YAML de 5.3 con cámara_matrix y distorsión")
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()
    run(args.calibration, args.output_dir)


if __name__ == "__main__":
    main()
