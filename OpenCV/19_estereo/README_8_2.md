# Calibración estéreo y rectificación (8.2)

El ejercicio genera un par virtual de cámaras pinhole y un tablero conocido en 18 poses. Detecta 42 esquinas interiores por pose, calibra cada cámara, estima la pose relativa y rectifica las imágenes. Como la escena tiene parámetros de referencia, se puede contrastar la baseline estimada con la definida al generarla.

La distorsión se fija a cero para aislar intrínsecos, extrínsecos y rectificación. El experimento de desfase empareja una imagen izquierda con la pose siguiente de la cámara derecha; ilustra un problema temporal en una escena móvil, no una tolerancia universal de sincronización.

## Ejecutar Python

Desde la raíz del repositorio:

```bash
python3 OpenCV/19_estereo/python/2_calibracion_estereo.py
```

En el repositorio de trabajo puede usarse `.venv/bin/python`. Se requieren `opencv-python-headless` y `numpy`.

## Compilar C++17

```bash
cmake -S OpenCV/19_estereo/cpp -B /tmp/cv-8-2
cmake --build /tmp/cv-8-2 --target calibracion_estereo
/tmp/cv-8-2/calibracion_estereo OpenCV/assets/19_estereo
```

## Salidas e interpretación

- `2_calibracion_rectificacion.png`: par sincronizado original y rectificado, puntos correspondientes, ROI individuales válidas y comparación del residuo vertical antes/después.
- `2_metricas_calibracion_estereo.csv` y `2_metricas_calibracion_estereo_cpp.csv`: RMS de calibración, baseline real/estimada, fracción de ROI común y residuos de las parejas sincronizadas y desfasadas.

Con OpenCV Python 4.14, la baseline estimada fue 119,80 mm frente a 120,08 mm generados. El p90 del residuo vertical sincronizado pasó de 3,20 px antes de rectificar a 0,30 px después. Las pequeñas diferencias entre CSV de Python y C++17 provienen de los builds de OpenCV. Son resultados de una escena sintética; no predicen la precisión de un sistema físico.
