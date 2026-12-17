#!/usr/bin/env python3
"""Compara Farneback denso con el movimiento sintetico conocido."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 640, 360
WINDOWS = (9, 21, 35)
FLOW_DISPLAY_MAX = 32.0
ERROR_DISPLAY_MAX = 5.0
SCRIPT = Path(__file__).resolve()
if SCRIPT.parent.name == "python" and SCRIPT.parent.parent.name == "17_flujo_optico":
    HERE = SCRIPT.parents[2] / "assets" / "17_flujo_optico"
else:
    HERE = SCRIPT.parents[2] / "Figuras" / "7_Movimiento_En_Secuencias_2D"


def textured_scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = rng.integers(35, 220, (HEIGHT, WIDTH), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), 0.6)
    for row in range(6):
        for col in range(10):
            x, y = 28 + col * 62, 25 + row * 57
            code = (row * 5 + col * 7 + seed) % 8
            cv2.rectangle(image, (x, y), (x + 45, y + 38), 20 + code * 28, 2)
            cv2.circle(image, (x + 13, y + 12), 4 + code % 4,
                       245 if code % 2 else 12, -1)
            cv2.line(image, (x + 4, y + 34), (x + 39, y + 6),
                     10 if code % 2 else 248, 2)
    return image


def make_translation() -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx, dy = 8.0, 5.0
    first = textured_scene(17)
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    second = cv2.warpAffine(first, transform, (WIDTH, HEIGHT),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    valid = (xx + dx < WIDTH) & (yy + dy < HEIGHT)
    ground_truth = np.zeros((HEIGHT, WIDTH, 2), np.float32)
    ground_truth[..., 0], ground_truth[..., 1] = dx, dy
    return "traslacion", first, second, ground_truth, valid


def make_layered_motion() -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    background = textured_scene(29)
    object_texture = textured_scene(47)
    first, second = background.copy(), background.copy()
    x0, y0, object_width, object_height = 175, 92, 190, 160
    dx, dy = 26, 12
    patch = object_texture[35:35 + object_height, 90:90 + object_width]
    new_rect = (x0 + dx, y0 + dy, object_width, object_height)
    first[y0:y0 + object_height, x0:x0 + object_width] = patch
    nx, ny, _, _ = new_rect
    second[ny:ny + object_height, nx:nx + object_width] = patch

    old_mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    new_mask = np.zeros_like(old_mask)
    cv2.rectangle(old_mask, (x0, y0), (x0 + object_width - 1, y0 + object_height - 1), 255, -1)
    cv2.rectangle(new_mask, (nx, ny), (nx + object_width - 1, ny + object_height - 1), 255, -1)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    source_to_target_x, source_to_target_y = xx + dx, yy + dy
    object_correspondence = (old_mask > 0) & (source_to_target_x < WIDTH) & (source_to_target_y < HEIGHT)
    object_correspondence &= new_mask[np.clip(source_to_target_y, 0, HEIGHT - 1),
                                      np.clip(source_to_target_x, 0, WIDTH - 1)] > 0
    background_correspondence = (old_mask == 0) & (new_mask == 0)
    valid = object_correspondence | background_correspondence
    ground_truth = np.zeros((HEIGHT, WIDTH, 2), np.float32)
    ground_truth[..., 0][object_correspondence] = dx
    ground_truth[..., 1][object_correspondence] = dy
    return "capas_y_occlusion", first, second, ground_truth, valid


def farneback(first: np.ndarray, second: np.ndarray, winsize: int) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        first, second, None, pyr_scale=0.5, levels=3, winsize=winsize,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


def endpoint_errors(flow: np.ndarray, ground_truth: np.ndarray,
                    valid: np.ndarray) -> np.ndarray:
    return np.linalg.norm(flow - ground_truth, axis=2)[valid]


def summarize(method: str, scenario: str, window: str, flow: np.ndarray,
              ground_truth: np.ndarray, valid: np.ndarray, image_size: int) -> dict[str, object]:
    errors = endpoint_errors(flow, ground_truth, valid)
    return {
        "escenario": scenario,
        "metodo": method,
        "ventana_px": window,
        "muestras_validas": int(len(errors)),
        "muestras_evaluables_pct_imagen": f"{100.0 * valid.mean():.2f}" if method == "Farneback_denso"
        else f"{100.0 * len(errors) / image_size:.2f}",
        "error_endpoint_medio_px": f"{float(np.mean(errors)):.4f}",
        "error_endpoint_mediano_px": f"{float(np.median(errors)):.4f}",
        "error_endpoint_p90_px": f"{float(np.percentile(errors, 90)):.4f}",
    }


def sparse_lk(first: np.ndarray, second: np.ndarray, ground_truth: np.ndarray,
              valid: np.ndarray, dense_flow: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    points = cv2.goodFeaturesToTrack(first, maxCorners=180, qualityLevel=.01,
                                     minDistance=12, blockSize=7)
    if points is None:
        raise RuntimeError("No se detectaron puntos para la comparación dispersa")
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        first, second, points, None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    if next_points is None or status is None:
        raise RuntimeError("Lucas–Kanade no devolvió puntos")
    p0, p1 = points.reshape(-1, 2), next_points.reshape(-1, 2)
    status_mask = status.reshape(-1).astype(bool)
    ix = np.clip(np.rint(p0[:, 0]).astype(int), 0, WIDTH - 1)
    iy = np.clip(np.rint(p0[:, 1]).astype(int), 0, HEIGHT - 1)
    inside_next = ((p1[:, 0] >= 0) & (p1[:, 0] < WIDTH) &
                   (p1[:, 1] >= 0) & (p1[:, 1] < HEIGHT))
    evaluated = status_mask & inside_next & valid[iy, ix]
    sparse_flow = p1 - p0
    errors = np.linalg.norm(sparse_flow[evaluated] - ground_truth[iy[evaluated], ix[evaluated]], axis=1)
    if not len(errors):
        raise RuntimeError("No quedaron tracks dispersos en regiones con referencia valida")
    overlay = cv2.cvtColor(second, cv2.COLOR_GRAY2BGR)
    # Malla de vectores Farneback para compararla visualmente con tracks LK seleccionados.
    yy_grid, xx_grid = np.mgrid[24:HEIGHT:48, 24:WIDTH:48]
    for y, x in zip(yy_grid.ravel(), xx_grid.ravel()):
        dx, dy = dense_flow[y, x]
        cv2.arrowedLine(overlay, (int(x), int(y)), (int(x + dx * 1.6), int(y + dy * 1.6)),
                        (180, 90, 20), 1, cv2.LINE_AA, tipLength=.25)
    for (x0, y0), (x1, y1), ok in zip(p0, p1, status_mask):
        if ok and 0 <= x1 < WIDTH and 0 <= y1 < HEIGHT:
            cv2.line(overlay, tuple(np.rint([x0, y0]).astype(int)),
                     tuple(np.rint([x1, y1]).astype(int)), (40, 190, 40), 1, cv2.LINE_AA)
            cv2.circle(overlay, tuple(np.rint([x1, y1]).astype(int)), 2, (20, 70, 230), -1)
    row = {
        "escenario": "",
        "metodo": "LucasKanade_dispersa",
        "ventana_px": "21",
        "muestras_validas": int(evaluated.sum()),
        "muestras_evaluables_pct_imagen": f"{100.0 * evaluated.sum() / (WIDTH * HEIGHT):.2f}",
        "error_endpoint_medio_px": f"{float(np.mean(errors)):.4f}",
        "error_endpoint_mediano_px": f"{float(np.median(errors)):.4f}",
        "error_endpoint_p90_px": f"{float(np.percentile(errors, 90)):.4f}",
    }
    return overlay, row


def hsv_flow(flow: np.ndarray) -> np.ndarray:
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=False)
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), np.uint8)
    hsv[..., 0] = np.uint8((angle * 90 / np.pi) % 180)
    hsv[..., 1] = 255
    hsv[..., 2] = np.uint8(np.clip(magnitude * 255 / FLOW_DISPLAY_MAX, 0, 255))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def error_image(flow: np.ndarray, ground_truth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    error = np.linalg.norm(flow - ground_truth, axis=2)
    normalized = np.uint8(np.clip(error * 255 / ERROR_DISPLAY_MAX, 0, 255))
    image = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    image[~valid] = (95, 95, 95)
    return image


def panel(image: np.ndarray, label: str) -> np.ndarray:
    resized = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    if resized.ndim == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    canvas = cv2.copyMakeBorder(resized, 28, 2, 2, 2,
                                cv2.BORDER_CONSTANT, value=(220, 220, 220))
    cv2.rectangle(canvas, (0, 0), (323, 27), (248, 248, 248), -1)
    cv2.putText(canvas, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def make_error_chart(path: Path, rows: list[dict[str, object]]) -> None:
    width, height = 1000, 460
    left, top, right, bottom = 85, 65, 960, 375
    image = np.full((height, width, 3), 250, np.uint8)
    values = [float(row["error_endpoint_medio_px"]) for row in rows
              if row["metodo"] == "Farneback_denso"]
    y_max = max(1.0, np.ceil(max(values) * 1.15 * 2) / 2)
    cv2.putText(image, "Error endpoint medio en regiones con referencia valida", (left, 32),
                cv2.FONT_HERSHEY_SIMPLEX, .62, (20, 20, 20), 1, cv2.LINE_AA)
    for tick in range(int(np.ceil(y_max * 2)) + 1):
        value = tick / 2
        y = bottom - int((bottom - top) * value / y_max)
        cv2.line(image, (left, y), (right, y), (220, 220, 220), 1)
        cv2.putText(image, f"{value:.1f}", (28, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    .38, (70, 70, 70), 1, cv2.LINE_AA)
    scenarios = ["traslacion", "capas_y_occlusion"]
    colors = [(210, 105, 25), (30, 145, 55), (40, 70, 215)]
    group_centers = [300, 720]
    for scenario, center in zip(scenarios, group_centers):
        for i, win in enumerate(WINDOWS):
            row = next(r for r in rows if r["escenario"] == scenario and
                       r["metodo"] == "Farneback_denso" and r["ventana_px"] == str(win))
            value = float(row["error_endpoint_medio_px"])
            x = center - 70 + i * 58
            y = bottom - int((bottom - top) * value / y_max)
            cv2.rectangle(image, (x, y), (x + 34, bottom), colors[i], -1)
            cv2.putText(image, str(win), (x + 3, bottom + 20), cv2.FONT_HERSHEY_SIMPLEX,
                        .4, (30, 30, 30), 1, cv2.LINE_AA)
        title = "Traslacion" if scenario == "traslacion" else "Capas + oclusion"
        cv2.putText(image, title, (center - 75, bottom + 46), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(image, "ventana winsize (px); pyr_scale=0.5, levels=3, iterations=3, poly_n=5, poly_sigma=1.2",
                (left, height - 19), cv2.FONT_HERSHEY_SIMPLEX, .42, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), image)


def make_metric_table(path: Path, rows: list[dict[str, object]]) -> None:
    width, height = 1120, 390
    image = np.full((height, width, 3), 250, np.uint8)
    cv2.putText(image, "Resumen de flujo: error y muestras evaluables",
                (32, 38), cv2.FONT_HERSHEY_SIMPLEX, .68, (20, 20, 20), 1, cv2.LINE_AA)
    columns = [(28, "Escenario"), (295, "Metodo / ventana"), (590, "Muestras"),
               (735, "Muestras eval. (%)"), (880, "EPE medio (px)"), (1010, "EPE p90 (px)")]
    for x, label in columns:
        cv2.putText(image, label, (x, 82), cv2.FONT_HERSHEY_SIMPLEX,
                    .43, (35, 35, 35), 1, cv2.LINE_AA)
    selected = [r for r in rows if r["metodo"] == "LucasKanade_dispersa" or
                (r["metodo"] == "Farneback_denso" and r["ventana_px"] == "21")]
    y = 124
    for row in selected:
        values = [str(row["escenario"]),
                  "Lucas-Kanade" if row["metodo"] == "LucasKanade_dispersa" else "Farneback / 21 px",
                  str(row["muestras_validas"]), str(row["muestras_evaluables_pct_imagen"]),
                  str(row["error_endpoint_medio_px"]), str(row["error_endpoint_p90_px"])]
        for (x, _), value in zip(columns, values):
            cv2.putText(image, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .43, (35, 35, 35), 1, cv2.LINE_AA)
        cv2.line(image, (28, y + 13), (1090, y + 13), (220, 220, 220), 1)
        y += 42
    cv2.putText(image, "Porcentaje de imagen evaluado: pixeles densos con referencia valida o tracks LK evaluables.",
                (28, height - 23), cv2.FONT_HERSHEY_SIMPLEX, .41, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), image)


def run(output_dir: Path) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [make_translation(), make_layered_motion()]
    rows: list[dict[str, object]] = []
    visual_rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for name, first, second, ground_truth, valid in scenarios:
        flows = {win: farneback(first, second, win) for win in WINDOWS}
        default_flow = flows[21]
        for win, flow in flows.items():
            rows.append(summarize("Farneback_denso", name, str(win), flow,
                                  ground_truth, valid, WIDTH * HEIGHT))
        sparse_image, sparse_row = sparse_lk(first, second, ground_truth, valid, default_flow)
        sparse_row["escenario"] = name
        rows.append(sparse_row)
        visual_rows.append((name, first, second, default_flow, ground_truth, valid, sparse_image))

    fieldnames = ["escenario", "metodo", "ventana_px", "muestras_validas",
                  "muestras_evaluables_pct_imagen", "error_endpoint_medio_px",
                  "error_endpoint_mediano_px", "error_endpoint_p90_px"]
    with (output_dir / "3_metricas_flujo_denso.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    figure_rows = []
    for name, first, second, flow, ground_truth, valid, sparse_image in visual_rows:
        safe = name.replace("_", " ")
        first_view = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
        second_view = cv2.cvtColor(second, cv2.COLOR_GRAY2BGR)
        if name == "capas_y_occlusion":
            cv2.rectangle(first_view, (175, 92), (364, 251), (255, 190, 25), 2)
            cv2.rectangle(second_view, (201, 103), (390, 262), (25, 120, 255), 2)
        figure_rows.append([
            panel(first_view, f"{safe}: t"),
            panel(second_view, f"{safe}: t+dt"),
            panel(hsv_flow(flow), "Farneback HSV; misma escala 0-32 px"),
            panel(error_image(flow, ground_truth, valid), "Error endpoint; gris = referencia invalida"),
            panel(sparse_image, "Farneback (azul) + tracks LK (verde)"),
        ])
    header = np.full((34, 5 * 324, 3), (248, 248, 248), np.uint8)
    cv2.putText(header, "Flujo denso vs campo conocido y puntos LK dispersos",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 20, 20), 1, cv2.LINE_AA)
    rows_img = [cv2.hconcat(items) for items in figure_rows]
    overview = cv2.vconcat([header, *rows_img])
    cv2.imwrite(str(output_dir / "3_Entrada_Y_Flujo_Denso.png"), overview)
    make_error_chart(output_dir / "3_Error_Por_Ventana.png", rows)
    make_metric_table(output_dir / "3_metricas_flujo_denso.png", rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    rows = run(args.output_dir)
    print(f"Filas de metricas: {len(rows)} | escenarios: 2 | salida: {args.output_dir.resolve()}")
    for row in rows:
        print(f"{row['escenario']:18s} {row['metodo']:20s} ventana={row['ventana_px']:>2s} "
              f"EPE medio={row['error_endpoint_medio_px']} px")


if __name__ == "__main__":
    main()
