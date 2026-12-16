#!/usr/bin/env python3
"""Inspecciona la entrega de cuadros de una cámara o de un archivo de vídeo."""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import cv2


def parse_source(value: str) -> int | str:
    """Interpreta una cadena numérica como índice de cámara."""
    try:
        return int(value)
    except ValueError:
        return value


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(round((len(ordered) - 1) * fraction), len(ordered) - 1)
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Registra dimensiones, propiedades informadas y tiempos de entrega "
            "de cuadros. Los tiempos se miden en el proceso anfitrión."
        )
    )
    parser.add_argument(
        "source",
        help="Índice de cámara (por ejemplo, 0) o ruta a un archivo de vídeo.",
    )
    parser.add_argument("--frames", type=int, default=300, help="Máximo de cuadros leídos (por defecto: 300).")
    parser.add_argument("--width", type=int, help="Solicita un ancho a la cámara.")
    parser.add_argument("--height", type=int, help="Solicita un alto a la cámara.")
    parser.add_argument("--fps", type=float, help="Solicita una frecuencia a la cámara.")
    parser.add_argument("--csv", type=Path, help="Guarda los tiempos de entrega en un CSV.")
    args = parser.parse_args()

    if args.frames < 1:
        parser.error("--frames debe ser mayor que cero")
    if any(value is not None and value <= 0 for value in (args.width, args.height, args.fps)):
        parser.error("width, height y fps solicitados deben ser mayores que cero")

    source = parse_source(args.source)
    is_camera = isinstance(source, int)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"No se pudo abrir la fuente: {args.source}", file=sys.stderr)
        return 2

    try:
        backend = capture.getBackendName()
    except (AttributeError, cv2.error):
        backend = "no informado por este backend"

    requested = {
        "ancho": (cv2.CAP_PROP_FRAME_WIDTH, args.width),
        "alto": (cv2.CAP_PROP_FRAME_HEIGHT, args.height),
        "fps": (cv2.CAP_PROP_FPS, args.fps),
    }
    property_results: list[tuple[str, float, bool, float]] = []
    for label, (property_id, value) in requested.items():
        if value is not None:
            accepted = capture.set(property_id, float(value))
            reported = capture.get(property_id)
            property_results.append((label, float(value), accepted, reported))

    reported_width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    reported_height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    reported_fps = capture.get(cv2.CAP_PROP_FPS)

    started = time.perf_counter()
    host_times: list[float] = []
    frame_shapes: set[tuple[int, int]] = set()
    failed_reads = 0
    consecutive_failures = 0

    while len(host_times) < args.frames:
        ok, frame = capture.read()
        observed_at = time.perf_counter()
        if not ok or frame is None or frame.size == 0:
            # El fin de un archivo es normal; una cámara suele indicar fin con
            # lecturas fallidas repetidas, así que se evita un bucle sin fin.
            if not is_camera:
                break
            failed_reads += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                break
            time.sleep(0.02)
            continue

        consecutive_failures = 0
        host_times.append(observed_at)
        frame_shapes.add((frame.shape[1], frame.shape[0]))

    capture.release()
    elapsed = time.perf_counter() - started

    intervals_ms = [
        (later - earlier) * 1000.0
        for earlier, later in zip(host_times, host_times[1:])
    ]
    delivered_rate = (len(host_times) - 1) / (host_times[-1] - host_times[0]) if len(host_times) > 1 else 0.0

    print(f"Fuente: {'cámara en vivo' if is_camera else 'archivo de vídeo'} ({args.source})")
    print(f"Backend: {backend}")
    print(f"Propiedades informadas antes de leer: {reported_width:g} × {reported_height:g}, {reported_fps:g} FPS")
    for label, requested_value, accepted, reported_value in property_results:
        print(
            f"Solicitud {label}: {requested_value:g}; set() devolvió {accepted}; "
            f"propiedad informada después de solicitar: {reported_value:g}"
        )
    print(f"Cuadros leídos: {len(host_times)}; lecturas fallidas: {failed_reads}")
    print(f"Dimensiones de cuadros observadas: {sorted(frame_shapes) or 'ninguna'}")
    if intervals_ms:
        print(
            "Intervalo entre entregas al programa: "
            f"mediana {statistics.median(intervals_ms):.3f} ms, "
            f"p95 {percentile(intervals_ms, 0.95):.3f} ms"
        )
        print(f"Ritmo de entrega al bucle: {delivered_rate:.2f} cuadros/s")
    else:
        print("No hay suficientes cuadros para calcular intervalos.")
    print(f"Tiempo total de lectura: {elapsed:.3f} s")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        origin = host_times[0] if host_times else started
        with args.csv.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(("indice", "tiempo_host_ms", "intervalo_entrega_ms", "ancho", "alto"))
            previous: float | None = None
            for index, observed_at in enumerate(host_times):
                interval_ms = "" if previous is None else f"{(observed_at - previous) * 1000.0:.6f}"
                width, height = next(iter(frame_shapes)) if len(frame_shapes) == 1 else ("variable", "variable")
                writer.writerow((index, f"{(observed_at - origin) * 1000.0:.6f}", interval_ms, width, height))
                previous = observed_at
        print(f"CSV guardado en: {args.csv}")

    if not is_camera:
        print(
            "Nota: al leer un archivo, el ritmo observado mide la velocidad de "
            "decodificación/entrega al programa; no es la frecuencia de captura original."
        )
    else:
        print(
            "Nota: los tiempos usan el reloj del proceso cuando read() devuelve. "
            "No sustituyen marcas temporales del sensor ni prueban sincronía o latencia extremo a extremo."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
