#!/usr/bin/env python3
"""Sigue esquinas sintéticas con Lucas–Kanade piramidal y registra pérdidas."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT, FRAME_COUNT = 640, 360, 36
TARGET_POINTS, REDETECT_BELOW = 110, 82
OCCLUSION = (220, 55, 205, 250)
SCRIPT = Path(__file__).resolve()
if SCRIPT.parent.name == "python" and SCRIPT.parent.parent.name == "17_flujo_optico":
    HERE = SCRIPT.parents[2] / "assets" / "17_flujo_optico"
else:
    HERE = SCRIPT.parents[2] / "Figuras" / "7_Movimiento_En_Secuencias_2D"
SNAPSHOTS = (6, 14, 23, 31)
LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


@dataclass
class Track:
    identifier: int
    point: np.ndarray
    trail: list[tuple[int, int]] = field(default_factory=list)
    active: bool = True


def textured_scene() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH), 224, np.uint8)
    for row in range(7):
        for col in range(11):
            x, y = 30 + col * 57, 28 + row * 48
            code = (row * 11 + col * 7) % 9
            cv2.rectangle(image, (x, y), (x + 42, y + 34), 25 + code * 24, 2)
            cv2.circle(image, (x + 13, y + 12), 4 + code % 4, 245 if code % 2 else 15, -1)
            cv2.line(image, (x + 4, y + 29), (x + 36, y + 5), 10 if code % 2 else 250, 2)
            cv2.rectangle(image, (x + 28, y + 20), (x + 37, y + 28), 240 if code % 2 else 20, -1)
    return image


def make_frame(base: np.ndarray, frame_index: int, total_dx: int) -> np.ndarray:
    frame = cv2.warpAffine(base, np.float32([[1, 0, total_dx], [0, 1, 0]]),
                           (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if 20 <= frame_index <= 25:
        x, y, width, height = OCCLUSION
        cv2.rectangle(frame, (x, y), (x + width, y + height), 128, -1)
        cv2.rectangle(frame, (x, y), (x + width, y + height), 35, 2)
        cv2.putText(frame, "OCULTADOR", (x + 22, y + 130), cv2.FONT_HERSHEY_SIMPLEX,
                    .7, 45, 2, cv2.LINE_AA)
    return frame


def step_dx(frame_index: int) -> int:
    if frame_index < 10:
        return 2
    if frame_index < 18:
        return 10
    return 3


def phase(frame_index: int) -> str:
    if frame_index <= 10:
        return "suave"
    if frame_index <= 18:
        return "rapido"
    if 20 <= frame_index <= 25:
        return "occlusion"
    return "recuperacion"


def detection_mask(frame_index: int, shape: tuple[int, int], points: list[np.ndarray]) -> np.ndarray:
    mask = np.full(shape, 255, np.uint8)
    if 20 <= frame_index <= 25:
        x, y, width, height = OCCLUSION
        cv2.rectangle(mask, (x - 12, y - 12), (x + width + 12, y + height + 12), 0, -1)
    for point in points:
        cv2.circle(mask, tuple(np.rint(point).astype(int)), 14, 0, -1)
    return mask


def seed_tracks(gray: np.ndarray, frame_index: int, start_id: int,
                existing: list[np.ndarray], limit: int) -> list[Track]:
    if limit <= 0:
        return []
    mask = detection_mask(frame_index, gray.shape, existing)
    found = cv2.goodFeaturesToTrack(gray, maxCorners=limit, qualityLevel=.012,
                                    minDistance=13, mask=mask, blockSize=7,
                                    useHarrisDetector=False)
    if found is None:
        return []
    return [Track(start_id + i, point.reshape(2).astype(np.float32),
                  [tuple(np.rint(point.reshape(2)).astype(int))])
            for i, point in enumerate(found)]


def color_for(identifier: int) -> tuple[int, int, int]:
    hue = (identifier * 37) % 180
    pixel = np.uint8([[[hue, 210, 255]]])
    return tuple(int(channel) for channel in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


def run(output_dir: Path) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = textured_scene()
    tracks: list[Track] = []
    next_id, total_dx = 0, 0
    rows: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    snapshots: dict[int, np.ndarray] = {}
    alive_counts: list[int] = []
    detected_counts: list[int] = []
    lost_counts: list[int] = []
    total_lost = 0

    for frame_index in range(FRAME_COUNT):
        if frame_index > 0:
            total_dx += step_dx(frame_index - 1)
        gray = make_frame(base, frame_index, total_dx)
        frame_detected = 0
        fb_values: list[float] = []

        if frame_index == 0:
            new_tracks = seed_tracks(gray, frame_index, next_id, [], TARGET_POINTS)
            tracks.extend(new_tracks)
            frame_detected = len(new_tracks)
            next_id += frame_detected
            events.extend({"frame": frame_index, "track_id": track.identifier,
                           "evento": "detectado", "error_fb_px": ""} for track in new_tracks)
        else:
            active_indices = [i for i, track in enumerate(tracks) if track.active]
            old_points = np.asarray([tracks[i].point for i in active_indices], np.float32).reshape(-1, 1, 2)
            if len(old_points):
                new_points, status_forward, _ = cv2.calcOpticalFlowPyrLK(
                    previous_gray, gray, old_points, None, **LK_PARAMS)
                if new_points is None:
                    new_points = np.zeros_like(old_points)
                    status_forward = np.zeros((len(old_points), 1), np.uint8)
                candidate = status_forward.reshape(-1).astype(bool)
                reverse_status = np.zeros(len(old_points), bool)
                fb_error = np.full(len(old_points), np.inf, np.float32)
                if np.any(candidate):
                    backward, status_backward, _ = cv2.calcOpticalFlowPyrLK(
                        gray, previous_gray, new_points[candidate], None, **LK_PARAMS)
                    selected = np.flatnonzero(candidate)
                    reverse_status[selected] = status_backward.reshape(-1).astype(bool)
                    if backward is not None:
                        fb_error[selected] = np.linalg.norm(
                            old_points[selected, 0] - backward[:, 0], axis=1)
                for j, track_index in enumerate(active_indices):
                    point = new_points[j, 0]
                    inside = 8 <= point[0] < WIDTH - 8 and 8 <= point[1] < HEIGHT - 8
                    if candidate[j] and reverse_status[j] and fb_error[j] <= 1.5 and inside:
                        track = tracks[track_index]
                        track.point = point.copy()
                        track.trail.append(tuple(np.rint(point).astype(int)))
                        fb_values.append(float(fb_error[j]))
                        events.append({"frame": frame_index, "track_id": track.identifier,
                                       "evento": "seguido", "error_fb_px": f"{fb_error[j]:.4f}"})
                    else:
                        tracks[track_index].active = False
                        total_lost += 1
                        if not candidate[j]:
                            reason = "estado_lk_invalido"
                        elif not reverse_status[j]:
                            reason = "sin_flujo_inverso"
                        elif fb_error[j] > 1.5:
                            reason = "inconsistencia_forward_backward"
                        else:
                            reason = "fuera_de_imagen"
                        events.append({"frame": frame_index, "track_id": tracks[track_index].identifier,
                                       "evento": reason,
                                       "error_fb_px": "" if not np.isfinite(fb_error[j]) else f"{fb_error[j]:.4f}"})

            active_points = [track.point for track in tracks if track.active]
            if len(active_points) < REDETECT_BELOW:
                new_tracks = seed_tracks(gray, frame_index, next_id, active_points,
                                         TARGET_POINTS - len(active_points))
                tracks.extend(new_tracks)
                frame_detected = len(new_tracks)
                next_id += frame_detected
                events.extend({"frame": frame_index, "track_id": track.identifier,
                               "evento": "detectado", "error_fb_px": ""} for track in new_tracks)

        active_count = sum(track.active for track in tracks)
        alive_counts.append(active_count)
        detected_counts.append(frame_detected)
        lost_counts.append(total_lost)
        rows.append({
            "frame": frame_index,
            "fase": phase(frame_index),
            "desplazamiento_generado_px": 0 if frame_index == 0 else step_dx(frame_index - 1),
            "detectados": frame_detected,
            "activos": active_count,
            "perdidos_acumulados": total_lost,
            "error_forward_backward_medio_px": "" if not fb_values else f"{np.mean(fb_values):.4f}",
        })

        if frame_index in SNAPSHOTS:
            canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for track in tracks:
                if track.identifier % 3 != 0:  # Subconjunto para que las trayectorias se lean en la figura.
                    continue
                color = color_for(track.identifier)
                for a, b in zip(track.trail, track.trail[1:]):
                    cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)
                if track.active:
                    cv2.circle(canvas, tuple(np.rint(track.point).astype(int)), 4, color, -1, cv2.LINE_AA)
            label = f"frame {frame_index}: {phase(frame_index)} | activos={active_count}"
            cv2.rectangle(canvas, (0, 0), (WIDTH, 32), (245, 245, 245), -1)
            cv2.putText(canvas, label, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, .55,
                        (20, 20, 20), 1, cv2.LINE_AA)
            snapshots[frame_index] = canvas

        previous_gray = gray

    with (output_dir / "2_resumen_tracks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "2_eventos_tracks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["frame", "track_id", "evento", "error_fb_px"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(events)

    panels = [cv2.copyMakeBorder(snapshots[index], 2, 2, 2, 2,
                                 cv2.BORDER_CONSTANT, value=(200, 200, 200)) for index in SNAPSHOTS]
    montage = cv2.vconcat((cv2.hconcat(panels[:2]), cv2.hconcat(panels[2:])))
    if not cv2.imwrite(str(output_dir / "2_trayectorias_lucas_kanade.png"), montage):
        raise RuntimeError("No se pudo guardar la figura de trayectorias")
    save_count_plot(output_dir / "2_estado_tracks.png", alive_counts, detected_counts, lost_counts)
    return rows


def save_count_plot(path: Path, alive: list[int], detected: list[int], lost: list[int]) -> None:
    width, height = 960, 440
    image = np.full((height, width, 3), 250, np.uint8)
    left, top, right, bottom = 65, 55, width - 25, height - 58
    y_max = max(TARGET_POINTS, max(detected), max(lost))
    y_max = ((y_max + 19) // 20) * 20
    cv2.putText(image, "Tracks a lo largo de la secuencia", (left, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 20, 20), 2, cv2.LINE_AA)
    for tick in range(0, y_max + 1, 20):
        y = bottom - int((bottom - top) * tick / y_max)
        cv2.line(image, (left, y), (right, y), (220, 220, 220), 1)
        cv2.putText(image, str(tick), (20, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.line(image, (left, top), (left, bottom), (30, 30, 30), 1)
    cv2.line(image, (left, bottom), (right, bottom), (30, 30, 30), 1)
    for frame_index in (0, 10, 20, 30):
        x = left + int((right - left) * frame_index / (FRAME_COUNT - 1))
        cv2.line(image, (x, bottom), (x, bottom + 5), (30, 30, 30), 1)
        cv2.putText(image, str(frame_index), (x - 6, bottom + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    .38, (60, 60, 60), 1, cv2.LINE_AA)

    def polyline(values: list[int], color: tuple[int, int, int]) -> None:
        points = []
        for i, value in enumerate(values):
            x = left + int((right - left) * i / (FRAME_COUNT - 1))
            y = bottom - int((bottom - top) * min(value, y_max) / y_max)
            points.append((x, y))
        cv2.polylines(image, [np.asarray(points, np.int32)], False, color, 2, cv2.LINE_AA)

    polyline(alive, (210, 80, 20))
    polyline(detected, (40, 145, 30))
    polyline(lost, (30, 30, 220))
    cv2.putText(image, "activos", (left + 10, height - 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (210, 80, 20), 2)
    cv2.putText(image, "nuevos detectados", (left + 150, height - 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 145, 30), 2)
    cv2.putText(image, "perdidos acumulados", (left + 390, height - 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (30, 30, 220), 2)
    cv2.imwrite(str(path), image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    rows = run(args.output_dir)
    print(f"Frames: {len(rows)} | puntos activos al final: {rows[-1]['activos']} | "
          f"perdidos acumulados: {rows[-1]['perdidos_acumulados']}")
    print(f"Resultados guardados en {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
