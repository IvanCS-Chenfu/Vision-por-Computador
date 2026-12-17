# Pose desde correspondencias 2D–3D (5.4)

El ejemplo sintetiza un bloque con puntos 3D repartidos en dos planos, los proyecta a una imagen con la matriz `K` y la distorsión guardadas por el subapartado 5.3, añade ruido gaussiano y sustituye 12 de 60 observaciones por píxeles atípicos. Compara `solvePnP` con `solvePnPRansac` y un refinamiento sobre los inliers. La rotación y la traslación verdaderas son conocidas, de modo que se pueden medir errores de pose además del error de reproyección.

La escena es sintética y está fijada por una semilla en cada implementación. Los generadores aleatorios de NumPy y C++ no producen la misma secuencia, así que los CSV de ambos lenguajes no son idénticos; la comparación muestra el mismo procedimiento y la misma tendencia, no una prueba bit a bit. Los puntos están expresados en unidades arbitrarias del objeto. La calibración de 5.3 debe ser de 640×480; su escala física no afecta a K, aunque aquí se usa para la distorsión y la proyección.

## Ejecutar

Desde la raíz del repositorio:

```bash
python3 OpenCV/09_transformaciones_geometricas/python/4_pose_pnp.py
cmake --build build/09_transformaciones_geometricas --target pose_pnp
./build/09_transformaciones_geometricas/pose_pnp
```

La calibración se lee por defecto de `OpenCV/assets/09_transformaciones_geometricas/3_calibracion.yaml`. Python permite cambiarla con `--calibration` y las salidas con `--output-dir`. C++ recibe opcionalmente la ruta del YAML y la de salida como primer y segundo argumento.

## Salidas

- `4_metricas_pose.csv`: errores de orientación/traslación, RMSE sobre pares verdaderos y pares detectados como inliers.
- `4_pose_estimada.csv`: vectores de rotación y traslación verdaderos y estimados.
- `4_correspondencias_y_reproyeccion.csv`: puntos 3D, píxeles ideales/observados, outliers y reproyección de ambos métodos.
- `4_Pose_PnP_Resultados.png`: correspondencias, ejes y comparación de métricas.
- `4_Pose_Odometria_SLAM.svg`: diferencia entre pose de una vista, odometría y SLAM.

Los parámetros de RANSAC (umbral de reproyección, confianza e iteraciones) afectan a qué observaciones se consideran inliers y se eligen para esta escena sintética; no son valores universales. Una pose correcta requiere correspondencias y calibración adecuadas. RANSAC no compensa intrínsecos erróneos ni un marco 3D mal definido.
