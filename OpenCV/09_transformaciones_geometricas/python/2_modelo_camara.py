#!/usr/bin/env python3
"""Proyecta puntos con un modelo pinhole y muestra la ambigüedad de profundidad."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480
FX, FY, CX, CY = 700.0, 720.0, 320.0, 240.0
R_VECTOR = np.array((0.0, math.radians(15.0), 0.0), dtype=np.float64)
T_VECTOR = np.array((0.1, -0.05, 0.2), dtype=np.float64)
WORLD_POINT = np.array((0.5, 0.5, 4.0), dtype=np.float64)


def camera_parameters() -> tuple[np.ndarray, np.ndarray]:
    rotation, _ = cv2.Rodrigues(R_VECTOR)
    intrinsic = np.array(((FX, 0.0, CX), (0.0, FY, CY), (0.0, 0.0, 1.0)), dtype=np.float64)
    return rotation, intrinsic


def project_manual(world_point: np.ndarray, rotation: np.ndarray, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    camera_point = rotation @ world_point + T_VECTOR
    if camera_point[2] <= 0.0:
        raise ValueError("El punto debe quedar delante de la cámara (Z_c > 0).")
    normalized = camera_point[:2] / camera_point[2]
    pixel_h = intrinsic @ np.array((normalized[0], normalized[1], 1.0))
    return camera_point, pixel_h[:2] / pixel_h[2]


def world_from_camera(camera_point: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    return rotation.T @ (camera_point - T_VECTOR)


def make_rows(rotation: np.ndarray, intrinsic: np.ndarray) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, np.ndarray]:
    camera_point, pixel = project_manual(WORLD_POINT, rotation, intrinsic)
    ray_direction = np.array(((pixel[0] - CX) / FX, (pixel[1] - CY) / FY, 1.0), dtype=np.float64)
    # La coordenada Z parametriza el mismo rayo retroproyectado.
    camera_points = (ray_direction * camera_point[2], ray_direction * (2.0 * camera_point[2]))
    world_points = tuple(world_from_camera(point, rotation) for point in camera_points)
    cv_points, _ = cv2.projectPoints(np.array(world_points), R_VECTOR, T_VECTOR,
                                    intrinsic, np.zeros(5, dtype=np.float64))
    cv_pixels = cv_points.reshape(-1, 2)

    rows = []
    for index, (name, world, camera, cv_pixel) in enumerate(zip(("P", "2P_en_rayo"), world_points, camera_points, cv_pixels)):
        manual_pixel = np.array((FX * camera[0] / camera[2] + CX,
                                 FY * camera[1] / camera[2] + CY))
        error = float(np.linalg.norm(manual_pixel - cv_pixel))
        rows.append({
            "punto": name,
            "X_mundo": f"{world[0]:.10f}", "Y_mundo": f"{world[1]:.10f}", "Z_mundo": f"{world[2]:.10f}",
            "X_camara": f"{camera[0]:.10f}", "Y_camara": f"{camera[1]:.10f}", "Z_camara": f"{camera[2]:.10f}",
            "u_manual_px": f"{manual_pixel[0]:.10f}", "v_manual_px": f"{manual_pixel[1]:.10f}",
            "u_opencv_px": f"{cv_pixel[0]:.10f}", "v_opencv_px": f"{cv_pixel[1]:.10f}",
            "error_manual_opencv_px": f"{error:.12e}",
        })
    if np.linalg.norm(cv_pixels[0] - cv_pixels[1]) > 1e-9:
        raise AssertionError("Dos puntos del mismo rayo deben proyectarse al mismo píxel ideal.")
    return rows, camera_point, pixel, cv_pixels


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_svg(path: Path, camera_point: np.ndarray, pixel: np.ndarray) -> None:
    u, v = pixel
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 760" role="img" aria-labelledby="title desc">
<title id="title">De un punto 3D a un píxel y de vuelta a un rayo</title>
<desc id="desc">Transformación de coordenadas mundo a cámara, proyección pinhole, conversión con intrínsecos y retroproyección que deja indeterminada la profundidad.</desc>
<defs>
 <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#34495e"/></marker>
 <marker id="blueArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#2878b5"/></marker>
 <marker id="orangeArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#d97823"/></marker>
 <style>
 text {{ font-family: 'DejaVu Sans', sans-serif; fill:#243447; }}
 .title {{font-size:30px;font-weight:700}} .sub {{font-size:17px;fill:#536579}}
 .head {{font-size:19px;font-weight:700}} .label {{font-size:15px}} .small {{font-size:13px;fill:#536579}}
 .eq {{font-family: 'DejaVu Sans Mono', monospace;font-size:17px;fill:#123c5a}}
 .card {{fill:#fff;stroke:#d2dbe4;stroke-width:2;rx:16}}
 </style>
</defs>
<rect width="1280" height="760" fill="#f3f6f9"/>
<text x="40" y="52" class="title">Formación de imagen: mundo → cámara → píxel</text>
<text x="40" y="82" class="sub">Modelo pinhole ideal. Las lentes reales añaden distorsión y efectos ópticos.</text>

<!-- Flujo algebraico -->
<rect x="40" y="112" width="205" height="104" class="card"/>
<text x="62" y="145" class="head">1. Punto en mundo</text>
<text x="62" y="178" class="eq">P_w = (X_w,Y_w,Z_w)</text>
<line x1="252" y1="164" x2="304" y2="164" stroke="#34495e" stroke-width="3" marker-end="url(#arrow)"/>
<rect x="315" y="112" width="255" height="104" class="card"/>
<text x="338" y="145" class="head">2. Marco de cámara</text>
<text x="338" y="178" class="eq">P_c = R P_w + t</text>
<line x1="577" y1="164" x2="630" y2="164" stroke="#34495e" stroke-width="3" marker-end="url(#arrow)"/>
<rect x="640" y="112" width="255" height="104" class="card"/>
<text x="663" y="145" class="head">3. Perspectiva</text>
<text x="663" y="178" class="eq">x = X_c/Z_c, y = Y_c/Z_c</text>
<line x1="902" y1="164" x2="955" y2="164" stroke="#34495e" stroke-width="3" marker-end="url(#arrow)"/>
<rect x="965" y="112" width="275" height="104" class="card"/>
<text x="988" y="145" class="head">4. Coordenadas de píxel</text>
<text x="988" y="178" class="eq">[u,v,1]ᵀ ∼ K[x,y,1]ᵀ</text>

<!-- Geometría -->
<rect x="40" y="240" width="760" height="400" class="card"/>
<text x="65" y="275" class="head">Corte Y_c-Z_c del marco de cámara</text>
<line x1="150" y1="420" x2="735" y2="420" stroke="#52677c" stroke-width="2" marker-end="url(#arrow)"/>
<text x="690" y="449" class="label">+Z_c (hacia la escena)</text>
<!-- centro óptico y ejes -->
<circle cx="150" cy="420" r="9" fill="#213f5b"/>
<text x="72" y="468" class="label">Centro óptico</text>
<line x1="150" y1="420" x2="150" y2="535" stroke="#228b62" stroke-width="3" marker-end="url(#arrow)"/>
<text x="82" y="559" class="small">+Y_c (abajo)</text>
<!-- plano virtual, punto y rayo -->
<line x1="310" y1="330" x2="310" y2="610" stroke="#6e8aa3" stroke-width="3" stroke-dasharray="8 6"/>
<text x="258" y="315" class="small">Plano virtual</text><text x="278" y="337" class="small">focal f</text>
<line x1="150" y1="420" x2="655" y2="478" stroke="#2878b5" stroke-width="3" marker-end="url(#blueArrow)"/>
<circle cx="655" cy="478" r="10" fill="#2878b5"/>
<text x="669" y="483" class="label">P_c</text>
<circle cx="310" cy="438" r="8" fill="#d97823"/>
<text x="326" y="443" class="small">intersección con el plano</text>
<line x1="150" y1="420" x2="310" y2="438" stroke="#d97823" stroke-width="2" stroke-dasharray="7 5"/>
<text x="380" y="568" class="eq">x_n = X_c/Z_c ; y_n = Y_c/Z_c</text>
<text x="380" y="597" class="small">La división por Z explica que puntos lejanos se proyecten más cerca del centro.</text>

<!-- Píxel y rayo inverso -->
<rect x="825" y="240" width="415" height="400" class="card"/>
<text x="850" y="275" class="head">Un píxel no determina la distancia</text>
<rect x="880" y="320" width="300" height="190" fill="#f8fbfd" stroke="#8399ad" stroke-width="2"/>
<line x1="1030" y1="320" x2="1030" y2="510" stroke="#b4c1cc" stroke-width="1"/>
<line x1="880" y1="415" x2="1180" y2="415" stroke="#b4c1cc" stroke-width="1"/>
<circle cx="1030" cy="415" r="7" fill="#536579"/>
<text x="1042" y="435" class="small">punto principal (c_x,c_y)</text>
<circle cx="{880 + u/640*300:.1f}" cy="{320 + v/480*190:.1f}" r="10" fill="#d97823" stroke="white" stroke-width="3"/>
<text x="850" y="540" class="eq">píxel ≈ ({u:.1f}, {v:.1f})</text>
<text x="850" y="575" class="label">Retroproyectar: el punto puede estar en</text>
<text x="850" y="604" class="eq">P_c(λ) = λ K⁻¹[u,v,1]ᵀ</text>

<!-- Matrices y caveat -->
<rect x="40" y="660" width="1200" height="70" rx="14" fill="#e6eef5" stroke="#c6d4e0" stroke-width="1.5"/>
<text x="62" y="691" class="eq">K = [[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]]</text>
<text x="62" y="715" class="small">f_x,f_y se expresan en píxeles. La distorsión de lente se modela aparte; la profundidad de campo es un fenómeno óptico adicional.</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def put_label(image: np.ndarray, text: str, origin: tuple[int, int], scale: float = 0.62,
              color: tuple[int, int, int] = (35, 48, 62)) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def make_result_figure(camera_point: np.ndarray, pixel: np.ndarray, path: Path) -> None:
    canvas = np.full((700, 1400, 3), (246, 248, 250), dtype=np.uint8)
    cv2.putText(canvas, "Un pixel ideal, dos profundidades", (42, 48), cv2.FONT_HERSHEY_SIMPLEX,
                0.95, (28, 48, 68), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Izquierda: dos puntos 3D en un rayo. Derecha: ambos llegan al mismo pixel.",
                (43, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 95, 110), 1, cv2.LINE_AA)

    # Panel izquierdo: diagrama Xc-Zc en perspectiva lateral.
    cv2.rectangle(canvas, (35, 115), (690, 650), (255, 255, 255), -1)
    cv2.rectangle(canvas, (35, 115), (690, 650), (205, 215, 224), 2)
    put_label(canvas, "Marco camara (Xc-Zc)", (58, 150), 0.62)
    ox, oy = 100, 565
    cv2.arrowedLine(canvas, (ox, oy), (640, oy), (80, 98, 116), 2, cv2.LINE_AA, tipLength=0.02)
    cv2.arrowedLine(canvas, (ox, oy), (ox, 195), (80, 98, 116), 2, cv2.LINE_AA, tipLength=0.03)
    put_label(canvas, "Zc adelante", (530, 596), 0.48)
    put_label(canvas, "Xc", (70, 190), 0.48)
    scale = 55.0
    point_a = (int(ox + camera_point[2] * scale), int(oy - camera_point[0] * scale))
    point_b = (int(ox + 2.0 * camera_point[2] * scale), int(oy - 2.0 * camera_point[0] * scale))
    center = (ox, oy)
    cv2.circle(canvas, center, 8, (35, 56, 76), -1, cv2.LINE_AA)
    cv2.line(canvas, center, point_b, (40, 125, 185), 3, cv2.LINE_AA)
    cv2.circle(canvas, point_a, 9, (217, 120, 35), -1, cv2.LINE_AA)
    cv2.circle(canvas, point_b, 9, (40, 125, 185), -1, cv2.LINE_AA)
    put_label(canvas, f"P1  Zc={camera_point[2]:.2f}", (point_a[0] - 25, point_a[1] - 16), 0.48, (170, 82, 20))
    put_label(canvas, f"P2  Zc={2*camera_point[2]:.2f}", (point_b[0] - 25, point_b[1] - 16), 0.48, (28, 98, 150))
    put_label(canvas, "Comparten direccion desde el centro optico.", (58, 625), 0.44, (80, 95, 110))

    # Panel derecho: sensor with two overlapping projections.
    cv2.rectangle(canvas, (720, 115), (1365, 675), (255, 255, 255), -1)
    cv2.rectangle(canvas, (720, 115), (1365, 675), (205, 215, 224), 2)
    put_label(canvas, "Plano imagen (640 x 480 px)", (746, 150), 0.62)
    left, top, width, height = 770, 190, 540, 405
    cv2.rectangle(canvas, (left, top), (left + width, top + height), (247, 250, 252), -1)
    cv2.rectangle(canvas, (left, top), (left + width, top + height), (115, 137, 155), 2)
    u_scale, v_scale = width / WIDTH, height / HEIGHT
    principal = (int(left + CX * u_scale), int(top + CY * v_scale))
    projected = (int(left + pixel[0] * u_scale), int(top + pixel[1] * v_scale))
    cv2.line(canvas, (principal[0], top), (principal[0], top + height), (207, 216, 224), 1)
    cv2.line(canvas, (left, principal[1]), (left + width, principal[1]), (207, 216, 224), 1)
    cv2.drawMarker(canvas, principal, (95, 110, 125), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    cv2.circle(canvas, projected, 11, (217, 120, 35), -1, cv2.LINE_AA)
    cv2.circle(canvas, projected, 6, (40, 125, 185), -1, cv2.LINE_AA)
    put_label(canvas, "P1 y P2 coinciden", (projected[0] - 168, projected[1] - 22), 0.46, (45, 70, 90))
    put_label(canvas, f"pixel = ({pixel[0]:.2f}, {pixel[1]:.2f})", (785, 615), 0.52)
    put_label(canvas, "Sin otra pista, la imagen no permite elegir P1 o P2.",
              (785, 650), 0.42, (80, 95, 110))
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"No se pudo guardar {path}")


def run(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rotation, intrinsic = camera_parameters()
    rows, camera_point, pixel, cv_pixels = make_rows(rotation, intrinsic)
    write_csv(rows, output_dir / "2_proyeccion_puntos.csv")
    make_svg(output_dir / "2_Proyeccion_Camara.svg", camera_point, pixel)
    make_result_figure(camera_point, pixel, output_dir / "2_Ambiguedad_Profundidad.png")
    max_error = max(float(row["error_manual_opencv_px"]) for row in rows)
    print(f"Frame cámara: +X derecha, +Y abajo, +Z adelante; R_y=15 deg; t={T_VECTOR.tolist()}")
    print(f"K: fx={FX:g}, fy={FY:g}, cx={CX:g}, cy={CY:g} px")
    print(f"Píxel compartido: ({pixel[0]:.6f}, {pixel[1]:.6f}) px; profundidades Zc={camera_point[2]:.6f} y {2*camera_point[2]:.6f}")
    print(f"Diferencia máxima proyección manual/OpenCV: {max_error:.3e} px")
    print(f"Diferencia entre proyecciones sobre el mismo rayo: {np.linalg.norm(cv_pixels[0]-cv_pixels[1]):.3e} px")
    print(f"Filas CSV: {len(rows)}; figura y diagrama: {output_dir}")


def main() -> None:
    project_dir = Path(__file__).resolve().parents[2]
    default_output = (project_dir / "assets" / "09_transformaciones_geometricas"
                      if (project_dir / "assets").is_dir()
                      else project_dir / "Figuras" / "5_Geometria_De_Camara_Y_Transformaciones")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
