# Triangulación, profundidad e incertidumbre (8.4)

El ejercicio construye una escena estéreo rectificada de geometría conocida (`f=320 px`, baseline `B=0,12 m`) y un mapa de disparidad con regiones a distintas profundidades y una máscara de valores inválidos. Reproyecta el mapa denso con `Q`, triangula puntos aislados con `P1/P2` y compara las posiciones 3D con las referencias.

La escena es geométrica y sintética: no vuelve a estimar correspondencias como en 8.3. Así separa el error de reconstrucción 3D del matching. Se introducen perturbaciones deterministas de hasta 0,25, 0,5 y 1 px en disparidad, además de errores controlados en focal y baseline.

## Ejecutar Python

Desde la raíz del repositorio:

```bash
python3 OpenCV/19_estereo/python/4_triangulacion_y_profundidad.py
```

En el repositorio de trabajo puede usarse `.venv/bin/python`. Se requieren `opencv-python-headless` y `numpy`.

## Compilar y ejecutar C++17

```bash
cmake -S OpenCV/19_estereo/cpp -B /tmp/cv-8-4
cmake --build /tmp/cv-8-4 --target triangulacion_y_profundidad
/tmp/cv-8-4/triangulacion_y_profundidad OpenCV/assets/19_estereo
```

El argumento final es el directorio de salida. Los resultados de Python y C++17 usan nombres diferenciados para que ambas ejecuciones puedan conservarse.

## Salidas e interpretación

- `4_sensibilidad_profundidad.png`: curva `Z=fB/d` y bandas correspondientes a un error de disparidad de ±0,5 y ±1 px.
- `4_rayos_incertidumbre.svg`: esquema de rayos, baseline y efecto de la incertidumbre de correspondencia en puntos cercanos/lejanos.
- `4_metricas_profundidad.csv` y `4_metricas_profundidad_cpp.csv`: cobertura y errores de profundidad en cada escenario.
- `4_puntos_triangulados.csv` y `4_puntos_triangulados_cpp.csv`: seis puntos reconstruidos con `triangulatePoints`, error 3D y reproyección.
- `4_nube_inicial_python.ply` y `4_nube_inicial_cpp.ply`: nube inicial de 19 431 puntos, muestreada cada dos píxeles y filtrada con la máscara. Las coordenadas están en metros y en el marco de la cámara izquierda.

Con los parámetros y la escena de referencia, el error medio de profundidad fue 0,0453 m para perturbación de hasta 0,25 px, 0,0905 m para 0,5 px y 0,1814 m para 1 px. Un error de +1 % en focal produjo 1 % de error relativo medio; perturbar focal y baseline +1 % produjo aproximadamente 2 %. Son resultados de esta escena ideal, no una cota general de precisión.

La máscara excluye bordes y una franja sin correspondencia; esos píxeles no se dividen ni se escriben en la nube. El error de reproyección comprueba coherencia geométrica, pero por sí solo no demuestra que la calibración real sea correcta.
