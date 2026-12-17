#!/usr/bin/env python3
"""Compara filtros de correspondencia SIFT/ORB con una pareja sintética conocida."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 720, 480
RATIO_LIMIT = 0.75
GT_TOLERANCE_PX = 6.0
SHOW_LIMIT = 24


def make_scene() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH), 232, np.uint8)
    # Motivos repetidos para crear descriptores localmente ambiguos.
    for row in range(4):
        for col in range(6):
            x, y = 18 + col * 114, 18 + row * 108
            cv2.rectangle(image, (x, y), (x + 82, y + 72), 178, -1)
            cv2.rectangle(image, (x, y), (x + 82, y + 72), 40, 2)
            cv2.rectangle(image, (x + 11, y + 12), (x + 35, y + 34), 238, -1)
            cv2.rectangle(image, (x + 46, y + 12), (x + 70, y + 34), 58, -1)
            cv2.line(image, (x + 12, y + 52), (x + 70, y + 52), 235, 3)
            cv2.circle(image, (x + 41, y + 43), 8, 25, 2)
    # Zona asimétrica con detalles únicos para dar puntos distintivos.
    cv2.rectangle(image, (235, 145), (495, 345), 72, -1)
    cv2.rectangle(image, (235, 145), (495, 345), 250, 4)
    cv2.circle(image, (300, 210), 42, 242, 4)
    cv2.circle(image, (300, 210), 13, 30, -1)
    cv2.line(image, (354, 180), (450, 180), 245, 5)
    cv2.line(image, (354, 201), (423, 201), 190, 3)
    cv2.line(image, (355, 222), (465, 310), 245, 4)
    cv2.line(image, (465, 222), (355, 310), 120, 4)
    cv2.rectangle(image, (377, 238), (439, 287), 248, -1)
    cv2.circle(image, (407, 262), 11, 42, -1)
    cv2.putText(image, "CV", (260, 326), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 240, 2, cv2.LINE_AA)
    # Señal asimétrica adicional, separada de la región repetitiva.
    polygon = np.array([[570, 360], [625, 345], [665, 385], [628, 440], [575, 420]], np.int32)
    cv2.polylines(image, [polygon], True, 25, 4, cv2.LINE_AA)
    cv2.line(image, (582, 405), (650, 366), 250, 4, cv2.LINE_AA)
    cv2.circle(image, (620, 395), 10, 25, -1, cv2.LINE_AA)
    return image


def make_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = make_scene()
    center = (WIDTH / 2.0, HEIGHT / 2.0)
    affine = cv2.getRotationMatrix2D(center, 12.0, 1.06)
    affine[0, 2] += 18.0
    affine[1, 2] -= 9.0
    target = cv2.warpAffine(source, affine, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=232)
    target = cv2.convertScaleAbs(target, alpha=0.92, beta=13)
    # Oclusión local: parte del contenido no tiene una pareja visible.
    cv2.rectangle(target, (500, 35), (590, 112), 225, -1)
    homography = np.vstack([affine, [0.0, 0.0, 1.0]])
    return source, target, homography


def detect_and_describe(method: str, image: np.ndarray):
    extractor = cv2.SIFT_create(nfeatures=1200) if method == "SIFT" else cv2.ORB_create(
        nfeatures=1200, WTA_K=2, scaleFactor=1.2, nlevels=8)
    return extractor.detectAndCompute(image, None)


def true_match(match, keypoints_a, keypoints_b, homography) -> tuple[bool, float]:
    point = np.array([*keypoints_a[match.queryIdx].pt, 1.0], np.float64)
    expected = homography @ point
    expected /= expected[2]
    observed = np.array(keypoints_b[match.trainIdx].pt, np.float64)
    error = float(np.linalg.norm(expected[:2] - observed))
    return error <= GT_TOLERANCE_PX, error


def compare_method(method: str, image_a: np.ndarray, image_b: np.ndarray, homography: np.ndarray):
    keypoints_a, descriptors_a = detect_and_describe(method, image_a)
    keypoints_b, descriptors_b = detect_and_describe(method, image_b)
    if descriptors_a is None or descriptors_b is None:
        raise RuntimeError(f"{method}: no se pudieron calcular descriptores en ambas imágenes")
    norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(normType=norm, crossCheck=False)
    nearest = matcher.match(descriptors_a, descriptors_b)
    knn = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    accepted_with_ratio = []
    ratios = []
    for pair in knn:
        if len(pair) < 2:
            continue
        first, second = pair
        ratio = float(first.distance / second.distance) if second.distance > 0 else float("inf")
        if first.distance < RATIO_LIMIT * second.distance:
            accepted_with_ratio.append((first, ratio))
            ratios.append(ratio)
    cross = cv2.BFMatcher(normType=norm, crossCheck=True).match(descriptors_a, descriptors_b)
    rows = []
    filters = {
        "vecino_mas_cercano": (nearest, []),
        "ratio_test": ([item[0] for item in accepted_with_ratio], ratios),
        "cross_check": (cross, []),
    }
    for filter_name, (matches, accepted_ratios) in filters.items():
        labels = [true_match(m, keypoints_a, keypoints_b, homography) for m in matches]
        correct = sum(is_true for is_true, _ in labels)
        rows.append({
            "metodo": method,
            "filtro": filter_name,
            "keypoints_A": len(keypoints_a),
            "keypoints_B": len(keypoints_b),
            "candidatos": len(matches),
            "correctos": correct,
            "falsos": len(matches) - correct,
            "precision": correct / len(matches) if matches else 0.0,
            "ratio_mediano_aceptado": float(np.median(accepted_ratios)) if accepted_ratios else "",
            "correlacion_maxima": "",
            "error_localizacion_px": "",
        })
    return keypoints_a, keypoints_b, filters, rows


def draw_pair_panel(canvas: np.ndarray, origin: tuple[int, int], image_a: np.ndarray, image_b: np.ndarray,
                    keypoints_a, keypoints_b, matches, homography, title: str, total: int) -> None:
    x0, y0 = origin
    scale = 0.43
    image_w, image_h = int(WIDTH * scale), int(HEIGHT * scale)
    left = cv2.resize(cv2.cvtColor(image_a, cv2.COLOR_GRAY2BGR), (image_w, image_h))
    right = cv2.resize(cv2.cvtColor(image_b, cv2.COLOR_GRAY2BGR), (image_w, image_h))
    canvas[y0 + 34:y0 + 34 + image_h, x0 + 10:x0 + 10 + image_w] = left
    right_x = x0 + 20 + image_w
    canvas[y0 + 34:y0 + 34 + image_h, right_x:right_x + image_w] = right
    cv2.putText(canvas, title, (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (35, 45, 55), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"mostrados {len(matches)} / {total}", (x0 + 10, y0 + image_h + 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (45, 55, 65), 1, cv2.LINE_AA)
    shown_correct = 0
    for match in matches:
        is_correct, _ = true_match(match, keypoints_a, keypoints_b, homography)
        shown_correct += int(is_correct)
        color = (42, 150, 65) if is_correct else (40, 55, 220)
        p1 = keypoints_a[match.queryIdx].pt
        p2 = keypoints_b[match.trainIdx].pt
        point_a = (int(x0 + 10 + p1[0] * scale), int(y0 + 34 + p1[1] * scale))
        point_b = (int(right_x + p2[0] * scale), int(y0 + 34 + p2[1] * scale))
        cv2.circle(canvas, point_a, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, point_b, 3, color, -1, cv2.LINE_AA)
        cv2.line(canvas, point_a, point_b, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"verdaderos segun la transformacion conocida: {shown_correct}",
                (x0 + 10, y0 + image_h + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (40, 105, 50), 1, cv2.LINE_AA)


def render_match_figure(method: str, image_a: np.ndarray, image_b: np.ndarray, keypoints_a, keypoints_b,
                        filters, homography, output: Path) -> None:
    canvas = np.full((690, 1470, 3), (248, 249, 251), np.uint8)
    cv2.putText(canvas, f"{method}: filtros de correspondencias (verde: compatible con la pareja sintetica; rojo: falso)",
                (26, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 48, 62), 2, cv2.LINE_AA)
    names = [("vecino_mas_cercano", "Vecino mas cercano"), ("ratio_test", "KNN + ratio, tau=0.75"),
             ("cross_check", "Cross-check mutuo")]
    origins = [(18, 60), (750, 60), (382, 375)]
    for (filter_name, title), origin in zip(names, origins):
        matches, _ = filters[filter_name]
        ordered = sorted(matches, key=lambda match: match.distance)
        draw_pair_panel(canvas, origin, image_a, image_b, keypoints_a, keypoints_b,
                        ordered[:SHOW_LIMIT], homography, title, len(matches))
    cv2.putText(canvas, "La etiqueta verde/roja usa solo la transformacion sintetica conocida; aqui no se estima una homografia.",
                (26, 675), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (65, 75, 85), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"No se pudo guardar {output}")


def render_template_figure(image_a: np.ndarray, image_b: np.ndarray, homography: np.ndarray,
                           output: Path) -> list[dict]:
    x, y, side = 331, 188, 64
    template = image_a[y:y + side, x:x + side]
    records = []
    response_maps = []
    cases = (("sin_transformacion", image_a, np.eye(3)),
             ("rotacion_escala_luz", image_b, homography))
    for name, image, expected_transform in cases:
        response = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        _, maximum, _, location = cv2.minMaxLoc(response)
        patch_center = expected_transform @ np.array([x + side / 2.0, y + side / 2.0, 1.0], np.float64)
        patch_center /= patch_center[2]
        expected_top_left = patch_center[:2] - side / 2.0
        error = float(np.linalg.norm(np.array(location, np.float64) - expected_top_left))
        records.append({"metodo": "plantilla", "filtro": name, "keypoints_A": "",
                        "keypoints_B": "", "candidatos": 1, "correctos": "", "falsos": "",
                        "precision": "", "ratio_mediano_aceptado": "", "correlacion_maxima": maximum,
                        "error_localizacion_px": error})
        response_maps.append(response)
    canvas = np.full((590, 1440, 3), (248, 249, 251), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Template matching busca un parche de tamano fijo", (28, 38), font, 0.72,
                (35, 48, 62), 2, cv2.LINE_AA)
    panels = [(image_a, response_maps[0], records[0], "Parche en la imagen original"),
              (image_b, response_maps[1], records[1], "La misma plantilla en la imagen transformada")]
    for i, (image, response, record, title) in enumerate(panels):
        x0 = 24 + i * 710
        resized = cv2.resize(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), (680, 453))
        cv2.putText(canvas, title, (x0, 73), font, 0.47, (40, 50, 60), 1, cv2.LINE_AA)
        canvas[87:540, x0:x0 + 680] = resized
        _, _, _, location = cv2.minMaxLoc(response)
        top_left = (x0 + int(location[0] * 680 / WIDTH), 87 + int(location[1] * 453 / HEIGHT))
        cv2.rectangle(canvas, top_left, (top_left[0] + int(side * 680 / WIDTH),
                                          top_left[1] + int(side * 453 / HEIGHT)), (20, 40, 225), 3)
        cv2.putText(canvas, f"correlacion maxima={record['correlacion_maxima']:.3f}; error={record['error_localizacion_px']:.1f}px",
                    (x0, 567), font, 0.46, (45, 55, 65), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"No se pudo guardar {output}")
    return records


def render_ratio_diagram(output: Path) -> None:
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 420" role="img" aria-labelledby="t d">
<title id="t">Ratio test y cross-check</title>
<desc id="d">El ratio test acepta si la distancia al vecino mas cercano es claramente menor que la del segundo. Cross-check exige que la mejor asociacion sea mutua.</desc>
<defs><style>text{font-family:DejaVu Sans,sans-serif;fill:#25384b}.title{font-size:27px;font-weight:700}.head{font-size:21px;font-weight:700}.body{font-size:17px}.small{font-size:14px;fill:#617286}.box{fill:#fff;stroke:#d2dce6;stroke-width:2}.line{stroke:#70869b;stroke-width:2}.good{fill:#34814b}.bad{fill:#bd5548}.arrow{stroke:#326b92;stroke-width:3;fill:none;marker-end:url(#m)}</style><marker id="m" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#326b92"/></marker></defs>
<rect width="1060" height="420" fill="#f2f5f8"/><text x="30" y="42" class="title">Dos criterios para descartar ambiguedad</text>
<g transform="translate(24 68)"><rect width="620" height="320" rx="16" class="box"/><text x="22" y="40" class="head">KNN y ratio test</text><text x="28" y="78" class="body">Descriptor A</text><line x1="160" y1="96" x2="570" y2="96" class="line"/><circle cx="258" cy="96" r="9" class="good"/><circle cx="430" cy="96" r="9" class="bad"/><text x="243" y="126" class="body">d₁</text><text x="415" y="126" class="body">d₂</text><path d="M258 154 v22 H430 v-22" class="arrow"/><text x="285" y="211" class="body">aceptar si d₁ / d₂ &lt; τ</text><text x="27" y="255" class="small">Un vecino claramente mas cercano sugiere menor ambiguedad local.</text><text x="27" y="283" class="small">τ depende de descriptor, datos y objetivo; no es una probabilidad.</text></g>
<g transform="translate(670 68)"><rect width="365" height="320" rx="16" class="box"/><text x="22" y="40" class="head">Cross-check</text><text x="28" y="83" class="body">A₁ → B₃</text><text x="28" y="122" class="body">B₃ → A₁</text><path d="M125 78 H286" class="arrow"/><path d="M286 116 H125" class="arrow"/><text x="28" y="180" class="body">La pareja se conserva si</text><text x="28" y="207" class="body">ambas direcciones la eligen.</text><text x="28" y="255" class="small">Criterio distinto del ratio test;</text><text x="28" y="279" class="small">puede devolver menos parejas.</text></g>
</svg>'''
    output.write_text(svg, encoding="utf-8")


def draw_input_pair(image_a: np.ndarray, image_b: np.ndarray, output: Path) -> None:
    canvas = np.full((570, 1480, 3), (248, 249, 251), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "Pareja sintetica: patrones repetidos y una region distintiva", (28, 38), font, 0.72,
                (35, 48, 62), 2, cv2.LINE_AA)
    for i, (image, label) in enumerate(((image_a, "Imagen A"), (image_b, "Imagen B transformada"))):
        x0 = 28 + i * 730
        resized = cv2.resize(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), (720, 480))
        cv2.putText(canvas, label, (x0 + 10, 74), font, 0.52, (35, 48, 62), 1, cv2.LINE_AA)
        canvas[82:562, x0:x0 + 720] = resized
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"No se pudo guardar {output}")


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = ["metodo", "filtro", "keypoints_A", "keypoints_B", "candidatos", "correctos", "falsos",
               "precision", "ratio_mediano_aceptado", "correlacion_maxima", "error_localizacion_px"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_a, image_b, homography = make_pair()
    if not cv2.imwrite(str(output_dir / "3_Imagen_A.png"), image_a):
        raise OSError("No se pudo guardar la imagen A")
    if not cv2.imwrite(str(output_dir / "3_Imagen_B.png"), image_b):
        raise OSError("No se pudo guardar la imagen B")
    draw_input_pair(image_a, image_b, output_dir / "3_Imagenes_Entrada.png")
    rows = []
    for method in ("SIFT", "ORB"):
        keypoints_a, keypoints_b, filters, method_rows = compare_method(method, image_a, image_b, homography)
        rows.extend(method_rows)
        render_match_figure(method, image_a, image_b, keypoints_a, keypoints_b, filters,
                            homography, output_dir / f"3_Matches_{method}.png")
        counts = ", ".join(f"{row['filtro']}={row['candidatos']} ({row['correctos']} correctos)"
                            for row in method_rows)
        print(f"{method}: {counts}")
    rows.extend(render_template_figure(image_a, image_b, homography, output_dir / "3_Correlacion_Plantilla.png"))
    render_ratio_diagram(output_dir / "3_Ratio_Y_CrossCheck.svg")
    write_csv(output_dir / "3_metricas_matching.csv", rows)
    print(f"OpenCV {cv2.__version__}; resultados: {output_dir}")


def default_output_dir() -> Path:
    script = Path(__file__).resolve()
    root = script.parents[2]
    public = root / "assets" / "16_matching_homografia"
    if public.is_dir():
        return public
    return root / "Figuras" / "6_Caracteristicas_Locales_Y_Correspondencias"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
