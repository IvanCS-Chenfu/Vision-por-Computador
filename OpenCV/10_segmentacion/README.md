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

## Subapartado 4.4 — Morfología matemática

`python/4_morfologia_matematica.py` y `cpp/4_morfologia_matematica.cpp` crean una máscara determinista con un hueco, trazos finos, objetos cercanos y puntos aislados. Comparan erosión, dilatación, apertura y cierre con elementos rectangulares, en cruz y elípticos de 3, 7 y 15 píxeles, además del gradiente morfológico. Para cada resultado registran área de píxeles, perímetro externo y componentes con conectividad 8.

Python genera una comparativa, una figura de hit-or-miss/esqueleto/envolvente convexa, una animación GIF que recorre los píxeles de salida al erosionar y dilatar con un elemento 3×3, y un CSV:

```bash
OpenCV/.venv/bin/python OpenCV/10_segmentacion/python/4_morfologia_matematica.py --output-dir OpenCV/assets/10_segmentacion
```

C++17 calcula y escribe las mismas métricas en CSV:

```bash
cmake -S OpenCV/10_segmentacion/cpp -B /tmp/cv-4-4
cmake --build /tmp/cv-4-4 --target morfologia_matematica
/tmp/cv-4-4/morfologia_matematica OpenCV/assets/10_segmentacion
```

Las comparativas usan una escena distinta de la animación para que se vean cambios de escala y topología. Las medidas son propias del patrón sintético, no umbrales universales para limpiar imágenes.

## Subapartado 4.5 — Representación y descriptores de forma y región

`python/5_descriptores_forma_region.py` y `cpp/5_descriptores_forma_region.cpp` crean una silueta cóncava con un hueco, un triángulo cóncavo y una elipse. Para cada máscara generan variantes trasladadas, rotadas, escaladas, reducidas de resolución y perturbadas en el borde. Registran área, perímetro, centroide, relación de aspecto de la caja, compacidad, componentes, huecos y siete momentos de Hu con escala logarítmica.

Python produce una figura de representaciones de la misma silueta, otra con las seis variantes y un CSV con las 18 combinaciones:

```bash
OpenCV/.venv/bin/python OpenCV/10_segmentacion/python/5_descriptores_forma_region.py --output-dir OpenCV/assets/10_segmentacion
```

C++17 calcula las mismas medidas y escribe el CSV:

```bash
cmake -S OpenCV/10_segmentacion/cpp -B /tmp/cv-4-5
cmake --build /tmp/cv-4-5 --target descriptores_forma_region
/tmp/cv-4-5/descriptores_forma_region OpenCV/assets/10_segmentacion
```

Las comparaciones muestran invariancias aproximadas y sensibilidad a la representación digital; no se usan para entrenar ni evaluar un clasificador.
