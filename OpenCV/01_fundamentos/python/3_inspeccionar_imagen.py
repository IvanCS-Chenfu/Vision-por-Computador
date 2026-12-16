#!/usr/bin/env python3
"""Inspecciona los datos de una imagen y crea una conversión lineal a uint8."""

import argparse

import cv2
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrada", help="ruta de la imagen de entrada")
    parser.add_argument("salida", help="ruta del PNG convertido a 8 bits")
    args = parser.parse_args()

    imagen = cv2.imread(args.entrada, cv2.IMREAD_UNCHANGED)
    if imagen is None:
        parser.error(f"no se pudo leer la imagen: {args.entrada}")

    canales = 1 if imagen.ndim == 2 else imagen.shape[2]
    minimo = float(np.min(imagen))
    maximo = float(np.max(imagen))
    print(f"Dimensiones: {imagen.shape[1]} × {imagen.shape[0]} px")
    print(f"Canales: {canales}")
    print(f"Tipo: {imagen.dtype}")
    print(f"Rango observado: [{minimo:g}, {maximo:g}]")

    if imagen.dtype not in (np.uint8, np.uint16):
        parser.error("la conversión didáctica admite imágenes uint8 o uint16")

    if maximo == minimo:
        conversion = np.zeros(imagen.shape, dtype=np.uint8)
        print("Rango constante: la salida se guarda con ceros.")
    else:
        escala = 255.0 / (maximo - minimo)
        conversion = np.rint((imagen.astype(np.float64) - minimo) * escala)
        conversion = np.clip(conversion, 0, 255).astype(np.uint8)
        print(f"Conversión lineal: x_8 = (x - {minimo:g}) × {escala:.6g}")

    if not cv2.imwrite(args.salida, conversion):
        parser.error(f"no se pudo guardar la imagen: {args.salida}")
    print(f"Salida: {conversion.dtype}, rango [{int(conversion.min())}, {int(conversion.max())}]")
    print(f"Conversión guardada en: {args.salida}")
    print("La escala depende de esta imagen y es solo para visualizarla.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
