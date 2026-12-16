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

## Subapartado 4.3 — Componentes, contornos y Hough

`python/3_componentes_contornos_hough.py` y `cpp/3_componentes_contornos_hough.cpp` usan dos escenas sintéticas deterministas. La primera separa componentes con conectividad 8, incluye dos regiones que se tocan en diagonal y un anillo con hueco; muestra estadísticas de píxeles, contornos y su jerarquía. La segunda contiene líneas parcialmente interrumpidas y círculos; aplica Canny, `HoughLinesP` y `HoughCircles` para que se vean las detecciones y los segmentos espurios que puede proponer Hough.

Python genera dos figuras y un CSV con cajas, áreas, perímetros, centroides, relación padre-hijo de contornos y primitivas detectadas:

```bash
OpenCV/.venv/bin/python OpenCV/10_segmentacion/python/3_componentes_contornos_hough.py --output-dir OpenCV/assets/10_segmentacion
```

C++17 imprime las mismas medidas principales y genera las figuras y el CSV:

```bash
cmake -S OpenCV/10_segmentacion/cpp -B /tmp/cv-4-3
cmake --build /tmp/cv-4-3 --target componentes_contornos_hough
/tmp/cv-4-3/componentes_contornos_hough OpenCV/assets/10_segmentacion
```

En la escena de ejemplo hay tres componentes con conectividad 8, cuatro contornos (incluida la frontera interior del anillo), diez segmentos y dos círculos. Las áreas de píxel y de contorno no son idénticas y las propuestas Hough dependen de la versión y los parámetros; los resultados no miden rendimiento general.
