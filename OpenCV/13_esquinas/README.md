# Harris, Shi–Tomasi y FAST (6.1)

Ejemplo didáctico asociado al subapartado 6.1. Compara los detectores sobre seis regiones sintéticas y varía el umbral/nivel de calidad para mostrar cantidad y distribución. Python genera figuras y CSV; C++17 genera la escena y CSV.

## Python

Requiere un entorno con los bindings de OpenCV 4.x activo.

```bash
python3 OpenCV/13_esquinas/python/1_detectores_puntos.py
```

## C++17

```bash
cmake -S OpenCV/13_esquinas/cpp -B build/13_esquinas
cmake --build build/13_esquinas
./build/13_esquinas/opencv_13_esquinas
```

El [README detallado](README_6_1.md) explica parámetros, resultados y límites. Las salidas se guardan en `OpenCV/assets/13_esquinas/`.
