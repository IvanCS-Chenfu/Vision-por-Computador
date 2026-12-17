# Transformaciones afines y proyectivas

Código didáctico asociado al apartado correspondiente de la wiki. Las versiones Python y C++ persiguen el mismo objetivo conceptual; no tienen por qué ser traducciones línea por línea.

## Ejecutar Python

```bash
python3 09_transformaciones_geometricas/python/main.py
```

## Compilar C++

```bash
cmake -S 09_transformaciones_geometricas/cpp -B build/09_transformaciones_geometricas
cmake --build build/09_transformaciones_geometricas
./build/09_transformaciones_geometricas/opencv_09_transformaciones_geometricas
```

## Coordenadas, transformaciones y remuestreo (5.1)

El ejemplo añadido usa una cuadrícula sintética con seis puntos para comparar una transformación afín y una homografía, actualizar coordenadas tras un recorte y una escala, y contrastar la interpolación por vecino cercano y bilineal. Python genera dos figuras; Python y C++17 escriben el mismo CSV de coordenadas y error de composición. La homografía se aplica a un plano y no representa profundidad ni paralaje de una escena 3D.

```bash
python3 09_transformaciones_geometricas/python/1_transformaciones_coordenadas.py
cmake --build build/09_transformaciones_geometricas --target transformaciones_coordenadas
./build/09_transformaciones_geometricas/transformaciones_coordenadas
```

Las figuras y el CSV se guardan en `assets/09_transformaciones_geometricas/`. El [README del ejemplo](README_5_1.md) documenta cada salida y permite elegir otra carpeta para Python.

## Modelo de cámara y proyección (5.2)

El ejemplo transforma un punto desde el mundo al marco de cámara y lo proyecta con el modelo pinhole. Comprueba el cálculo manual frente a `projectPoints` y genera dos puntos distintos sobre el mismo rayo inverso para demostrar la ambigüedad de profundidad. Python genera el diagrama SVG y la figura PNG; Python y C++17 escriben el CSV.

```bash
python3 09_transformaciones_geometricas/python/2_modelo_camara.py
cmake --build build/09_transformaciones_geometricas --target modelo_camara
./build/09_transformaciones_geometricas/modelo_camara
```

El ejemplo usa una cámara ideal sin distorsión y parámetros conocidos; no estima profundidad ni calibra una cámara. El [README del ejemplo](README_5_2.md) describe sus convenciones y salidas.


## Calibración y corrección de distorsión (5.3)

El ejemplo calibra con nueve vistas de un tablero y reserva cuatro imágenes para evaluar los parámetros globales con nuevas observaciones. Python produce figuras de cobertura, residuos por vista y corrección; Python y C++17 guardan YAML con la calibración y CSV con residuos por esquina, vista y zona. El tamaño físico de los cuadrados no está documentado: las traslaciones quedan en unidades del tablero.

```bash
python3 OpenCV/09_transformaciones_geometricas/python/3_calibracion_camara.py
cmake --build build/09_transformaciones_geometricas --target calibracion_camara
./build/09_transformaciones_geometricas/calibracion_camara
```

El [README del ejemplo](README_5_3.md) detalla las imágenes de entrada, partición, salidas y límites de las métricas.


## Pose desde correspondencias 2D–3D (5.4)

El ejemplo genera 60 puntos no coplanares, los proyecta con la calibración guardada en 5.3, añade ruido y 12 correspondencias erróneas. Compara PnP ordinario con `solvePnPRansac` y un refinamiento sobre inliers. Python crea la figura de resultados y el diagrama pose/odometría/SLAM; ambos lenguajes generan CSV con métricas, poses y reproyecciones. Los generadores aleatorios son deterministas dentro de cada lenguaje, pero producen muestras distintas.

```bash
python3 OpenCV/09_transformaciones_geometricas/python/4_pose_pnp.py
cmake --build build/09_transformaciones_geometricas --target pose_pnp
./build/09_transformaciones_geometricas/pose_pnp
```

El [README del ejemplo](README_5_4.md) explica la escena sintética y sus límites.
