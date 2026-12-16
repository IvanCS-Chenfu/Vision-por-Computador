# Umbralización y segmentación clásica

Código didáctico asociado al apartado correspondiente de la wiki. Las versiones Python y C++ persiguen el mismo objetivo conceptual; no tienen por qué ser traducciones línea por línea.

## Base del apartado

`main.py` y `cpp/main.cpp` son esqueletos asociados al tema.

## Subapartado 4.1 — Umbralización

Los ejemplos autónomos comparan umbral global, Otsu, adaptativo por media/gaussiano y `inRange` en HSV. Usan escenas sintéticas con máscaras de referencia para registrar precisión, recall, F1, IoU y falsos positivos sobre fondo.

Python genera dos figuras y un CSV:

```bash
OpenCV/.venv/bin/python OpenCV/10_segmentacion/python/1_umbralizacion.py --output-dir OpenCV/assets/10_segmentacion
```

C++17 imprime las mismas medidas:

```bash
cmake -S OpenCV/10_segmentacion/cpp -B /tmp/cv-4-1
cmake --build /tmp/cv-4-1
/tmp/cv-4-1/umbralizacion
```

Las figuras se guardan en `OpenCV/assets/10_segmentacion/`; los resultados corresponden únicamente a las escenas preparadas para el experimento.

## Subapartado 4.2 — Segmentación basada en regiones

Los ejemplos comparan un umbral con componentes conectadas frente a watershed controlado por dos, una o cuatro semillas sobre dos discos que se tocan. Python genera una figura conceptual, una comparación de las particiones y un CSV con recuento de regiones e IoU medio frente a las dos regiones de referencia.

```bash
OpenCV/.venv/bin/python OpenCV/10_segmentacion/python/2_segmentacion_regiones.py --output-dir OpenCV/assets/10_segmentacion
cmake -S OpenCV/10_segmentacion/cpp -B /tmp/cv-4-2
cmake --build /tmp/cv-4-2
/tmp/cv-4-2/segmentacion_regiones
```

El número de regiones muestra fusión o sobresegmentación causada por los marcadores en esta escena sintética; no es una comparación general de algoritmos.
