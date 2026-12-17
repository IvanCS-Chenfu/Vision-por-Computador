# Geometría epipolar

Recursos del apartado 8.1 de la [wiki de Visión 2D](https://github.com/IvanCS-Chenfu/Vision-por-Computador/wiki/Vision-2D-movimiento-y-estereo#81-geometria-epipolar).

El ejercicio construye dos vistas sintéticas desde puntos 3D con profundidad, añade ruido y outliers conocidos y compara la estimación de `F` y `E`. También ilustra la ambigüedad de una escena planar con puntos reservados fuera del plano.

Consulta [README_8_1.md](README_8_1.md) para el procedimiento, las salidas y la interpretación de las métricas.

## Ejecutar Python

Desde la raíz del repositorio:

```bash
python3 OpenCV/18_geometria_epipolar/python/1_geometria_epipolar.py
```

Requiere `opencv-python` y `numpy`. El programa guarda PNG, SVG y CSV en `OpenCV/assets/18_geometria_epipolar/`.

## Compilar C++17

```bash
cmake -S OpenCV/18_geometria_epipolar/cpp -B /tmp/cv-8-1
cmake --build /tmp/cv-8-1 --target geometria_epipolar
/tmp/cv-8-1/geometria_epipolar OpenCV/assets/18_geometria_epipolar
```

Los resultados exactos pueden diferir entre versiones/builds de OpenCV y generadores aleatorios; por eso las métricas de Python y C++ se guardan por separado.
