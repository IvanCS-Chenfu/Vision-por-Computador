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

## Convolución, correlación y plantillas (subapartado 2.4)

[`4_convolucion_y_plantillas.py`](python/4_convolucion_y_plantillas.py) ilustra la inversión del kernel, respuestas de kernels de suma 1 y 0, bordes y mapas de `TM_CCOEFF_NORMED` ante cambios controlados de posición, brillo, giro y escala. Genera cuatro figuras con prefijo `4_` y comprueba las respuestas numéricas.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/4_convolucion_y_plantillas.py
```

El equivalente C++17 está en [`cpp/4_convolucion_y_plantillas.cpp`](cpp/4_convolucion_y_plantillas.cpp). Se compila con el proyecto CMake de esta carpeta y comprueba el filtro manual, la separabilidad gaussiana y la localización ante cambios de posición y apariencia:

```bash
cmake -S OpenCV/05_color_histogramas/cpp -B /tmp/cv-2-4
cmake --build /tmp/cv-2-4
/tmp/cv-2-4/convolucion_y_plantillas
```

## Frecuencia espacial y transformada de Fourier (subapartado 2.5)

[`5_transformada_fourier.py`](python/5_transformada_fourier.py) genera patrones sinusoidales de baja/alta frecuencia y dos orientaciones, muestra los picos de la DFT centrada y verifica una reconstrucción DFT/IDFT. Después compara la supresión de interferencia periódica con un notch gaussiano simétrico frente al suavizado espacial, y observa el ringing de filtros paso bajo ideal y gaussiano. Produce cuatro figuras con prefijo `5_`.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/5_transformada_fourier.py --output-dir OpenCV/assets/05_color_histogramas
```

El equivalente C++17 está en [`cpp/5_transformada_fourier.cpp`](cpp/5_transformada_fourier.cpp); comprueba ubicación de picos, reconstrucción, atenuación de la frecuencia interferente y respuesta de los filtros. Se compila con el proyecto CMake de esta carpeta:

```bash
cmake -S OpenCV/05_color_histogramas/cpp -B /tmp/cv-2-5
cmake --build /tmp/cv-2-5
/tmp/cv-2-5/transformada_fourier
```

Los resultados cuantitativos dependen de la escena sintética; eliminar una frecuencia también puede borrar estructura real que coincida con ella.
