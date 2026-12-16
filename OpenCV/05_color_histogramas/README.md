# Espacios de color e histogramas

Código didáctico asociado al apartado correspondiente de la wiki. Las versiones Python y C++ persiguen el mismo objetivo conceptual; no tienen por qué ser traducciones línea por línea.

## Ejecutar Python

```bash
python3 05_color_histogramas/python/main.py
```

## Compilar C++

```bash
cmake -S 05_color_histogramas/cpp -B build/05_color_histogramas
cmake --build build/05_color_histogramas
./build/05_color_histogramas/opencv_05_color_histogramas
```

## Comparar espacios y umbrales de color (subapartado 2.1)

[`1_comparar_espacios_color.py`](python/1_comparar_espacios_color.py) genera una escena sintética reproducible con una pieza roja, un parche gris poco saturado, distractores azul/verde, sombra y reflejo. Crea también una variante con iluminación desigual y dominante cálido. Compara máscaras BGR, HSV (H sola y H con mínimo de S) y Lab, y guarda las entradas y las figuras en `../assets/05_color_histogramas/`.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/1_comparar_espacios_color.py
```

Los umbrales son didácticos y se ajustaron a esta escena sintética; no son universales.

## Vecindades, máscaras y ROI (subapartado 2.2)

[`2_vecindades_mascaras_roi.py`](python/2_vecindades_mascaras_roi.py) construye una máscara con bloques que se tocan en diagonal y compara sus componentes con conectividad 4/8. Combina formas con AND/OR/NOT, muestra una ROI como recorte y como máscara sobre el marco original, y compara vecindades de borde con constante, replicación y reflexión `BORDER_REFLECT_101`.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/2_vecindades_mascaras_roi.py
```

El script no necesita imágenes de entrada y guarda cuatro figuras con prefijo `2_` en `OpenCV/assets/05_color_histogramas/`.

## Histogramas, ROI y LUT (subapartado 2.3)

[`3_histogramas_roi_lut.py`](python/3_histogramas_roi_lut.py) crea una escena sintética y calcula distribuciones normalizadas global y de ROI. Construye franjas y mosaico con los mismos conteos por intensidad, aplica una LUT lineal por tramos y muestra el recorte de niveles resultante.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/3_histogramas_roi_lut.py
```

El script no usa imágenes externas y guarda cuatro figuras con prefijo `3_` en `OpenCV/assets/05_color_histogramas/`.
