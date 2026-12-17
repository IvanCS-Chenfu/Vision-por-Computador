# Geometría epipolar (8.1)

El ejercicio usa correspondencias sintéticas con etiquetas conocidas para aislar la geometría del detector y del descriptor. Proyecta puntos 3D en dos cámaras, añade ruido de localización y sustituye una parte de las correspondencias por pares falsos. La cámara y el movimiento relativo son sintéticos y conocidos.

## Ejecutar Python

Desde la raíz del repositorio GitHub:

```bash
python3 OpenCV/18_geometria_epipolar/python/1_geometria_epipolar.py
```

Requiere los paquetes Python `opencv-python` y `numpy`. Las figuras y métricas se guardan en `OpenCV/assets/18_geometria_epipolar/`.

Python estima la matriz fundamental `F` con RANSAC para umbrales de 1, 2 y 4 px. Estima también la matriz esencial `E` con la matriz intrínseca conocida. El ejemplo calcula precisión/recall de los inliers frente a las etiquetas sintéticas y los residuos de Sampson sobre las correspondencias aceptadas.

## Ejecutar C++17

```bash
cmake -S OpenCV/18_geometria_epipolar/cpp -B /tmp/cv-8-1
cmake --build /tmp/cv-8-1 --target geometria_epipolar
/tmp/cv-8-1/geometria_epipolar OpenCV/assets/18_geometria_epipolar
```

C++17 produce un CSV con las mismas columnas y escenarios, aunque su generador aleatorio y el build de OpenCV pueden dar resultados numéricos diferentes.

## Salidas

- `1_diagrama_geometria_epipolar.svg`: cámaras, baseline, punto 3D, plano epipolar, epípolos y líneas inducidas.
- `1_lineas_epipolares_ransac.png`: dos vistas sintéticas con líneas en ambos sentidos; verde identifica inliers verdaderos y rojo pares falsos/outliers.
- `1_metricas.csv`: barrido del umbral de `F`, estimación de `E` con `K` y residuos en la prueba de degeneración planar.
- `1_metricas_cpp.csv`: resultados del programa C++17.

La prueba planar construye varias matrices `F = [e']×H` compatibles con los mismos puntos de un plano. Todas tienen residuos pequeños en esos puntos, pero los residuos cambian en correspondencias reservadas de puntos fuera del plano. Es una demostración controlada de falta de unicidad, no un benchmark de una escena real.

La distancia de Sampson es una aproximación de primer orden al error geométrico y se informa en px² para `F`. La máscara RANSAC indica compatibilidad con el modelo y umbral, no una verdad semántica. En datos reales, la calidad de los keypoints, la distorsión, la distribución espacial y la escena afectan el resultado.
