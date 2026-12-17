# Calibración y corrección de distorsión (5.3)

El ejemplo calibra una cámara con el tablero del conjunto oficial `opencv/opencv/samples/data`. Usa 9 imágenes (`left01`–`left09`) para estimar intrínsecos, distorsión y pose por vista; las imágenes `left11`–`left14` se reservan para inspección independiente. Cada imagen contiene 54 esquinas interiores (patrón 9×6). La detección debe completarse en todas las vistas: ante archivos ausentes, resolución inconsistente o tablero no detectado, ambos programas informan el error y se detienen.

El conjunto no documenta la longitud física de los cuadrados. Se asigna una unidad por cuadrado, por lo que las traslaciones están en unidades del tablero y no en milímetros. Se ejecutó Python con OpenCV 4.14.0 y C++17 con OpenCV 4.6.0; las diferencias pequeñas entre métricas se deben a las versiones distintas de la biblioteca.

Las cuatro vistas reservadas se evalúan manteniendo fijos `K` y la distorsión estimados durante el ajuste, y resolviendo la pose individual con `solvePnP`. Por tanto, esto evalúa los parámetros globales con nuevas observaciones, pero no compara contra una pose física conocida.

## Ejecutar

Desde la raíz del repositorio:

```bash
python3 OpenCV/09_transformaciones_geometricas/python/3_calibracion_camara.py
cmake --build build/09_transformaciones_geometricas --target calibracion_camara
./build/09_transformaciones_geometricas/calibracion_camara
```

Python genera figuras y resultados; C++ genera tablas y parámetros. Ambos se pueden configurar con `--input-dir` y `--output-dir`. En el clon del repositorio, las entradas y salidas por defecto están bajo `OpenCV/assets/09_transformaciones_geometricas/`. En el workspace, las imágenes de entrada están junto a este README en `Ejercicios/5_Geometria_De_Camara_Y_Transformaciones/` y los resultados en `Figuras/5_Geometria_De_Camara_Y_Transformaciones/`.

## Salidas

- `3_calibracion.yaml`: matriz intrínseca, coeficientes de distorsión, dimensiones, patrón y partición de datos.
- `3_residuos_esquinas.csv`: punto observado/proyectado, vector de error y zona 3×3 para cada esquina (702 filas de datos).
- `3_residuos_por_vista.csv`: RMS, media y error máximo por imagen.
- `3_residuos_por_zona.csv`: RMS y media por región del sensor y partición.
- `3_Cobertura_Y_Residuales.png`: distribución de esquinas y RMS por vista.
- `3_Correccion_Distorsion.png`: vista reservada antes/después, con la región válida indicada.
- `3_Cobertura_De_Capturas.svg`: ilustración conceptual de cobertura diversa frente a capturas redundantes.

En esta ejecución, el RMS de ajuste es aproximadamente 0,4527 px y el ponderado sobre las vistas reservadas, 0,2959 px. No son umbrales universales ni mediciones de exactitud física. Hay una vista de entrenamiento con mayor residuo que las demás, lo cual motiva revisar errores por vista además del promedio.

Las imágenes del tablero proceden de [`opencv/opencv/samples/data`](https://github.com/opencv/opencv/tree/4.x/samples/data), bajo la licencia [Apache-2.0](https://github.com/opencv/opencv/blob/4.x/LICENSE). Se desconoce la longitud física de sus cuadrados.
