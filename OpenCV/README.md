# Entorno de trabajo de OpenCV

## Python

El entorno virtual local se crea en `.venv/` y no se versiona. Desde la raíz de este directorio:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Los paquetes Python y NumPy están fijados en `requirements.txt`. El `.gitignore` de la raíz del repositorio excluye `.venv/` y `__pycache__/`.

## Ejemplo de color (subapartado 2.1)

Desde la raíz del repositorio, ejecuta el generador y comparador de espacios de color:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/1_comparar_espacios_color.py
```

Guarda las dos escenas sintéticas y las figuras comparativas en `OpenCV/assets/05_color_histogramas/`.

## Ejemplo de vecindades y ROI (subapartado 2.2)

Compara componentes diagonales bajo conectividad 4/8, operaciones entre máscaras, coordenadas antes y después de recortar una ROI, y tres formas de completar una vecindad en el borde:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/2_vecindades_mascaras_roi.py
```

Guarda cuatro figuras reproducibles en `OpenCV/assets/05_color_histogramas/`.

## Ejemplo de histogramas y LUT (subapartado 2.3)

Compara histogramas normalizados global/ROI, dos imágenes distintas con igual histograma exacto y el efecto de una LUT lineal por tramos:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/3_histogramas_roi_lut.py
```

Guarda la escena y tres figuras en `OpenCV/assets/05_color_histogramas/`.

## Ejemplo de convolución, correlación y plantillas (subapartado 2.4)

Compara la respuesta de correlación y convolución, varios tratamientos de borde y la búsqueda de una plantilla ante cambios de posición, brillo, giro y escala:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/4_convolucion_y_plantillas.py
```

Guarda cuatro figuras reproducibles en `OpenCV/assets/05_color_histogramas/`. El ejemplo C++17 se compila con el CMake indicado en `OpenCV/05_color_histogramas/README.md`.

## C++

Los ejemplos C++ usan la instalación de desarrollo de OpenCV del sistema y se compilan mediante CMake o `pkg-config opencv4`; el entorno virtual Python no contiene bibliotecas C++.

## Ejemplo de frecuencia espacial y transformada de Fourier (subapartado 2.5)

Genera patrones con frecuencias conocidas, verifica la DFT/IDFT, elimina una interferencia periódica con un notch y compara ringing de máscaras de paso bajo:

```bash
OpenCV/.venv/bin/python OpenCV/05_color_histogramas/python/5_transformada_fourier.py --output-dir OpenCV/assets/05_color_histogramas
```

Guarda cuatro figuras reproducibles en `OpenCV/assets/05_color_histogramas/`. El equivalente C++17 y sus comandos de compilación están descritos en el [README de ejemplos de OpenCV](05_color_histogramas/README.md).

## Ejemplo de ruido y filtrado espacial (subapartado 3.1)

Compara cuatro filtros ante ruido gaussiano e impulsivo y comprueba el efecto de promediar cinco tomas de una escena estática:

```bash
OpenCV/.venv/bin/python OpenCV/06_filtrado_convolucion/python/1_ruido_filtrado_espacial.py --output-dir OpenCV/assets/06_filtrado_convolucion
```

Guarda tres figuras en `OpenCV/assets/06_filtrado_convolucion/`. El ejemplo C++17 y sus comandos están en el [README de filtrado y convolución](06_filtrado_convolucion/README.md).

## Ejemplo de filtrado en el dominio frecuencial (subapartado 3.2)

Visualiza cuatro máscaras y compara respuesta ideal/gaussiana, filtrado espacial equivalente y efecto del padding reflejado:

```bash
OpenCV/.venv/bin/python OpenCV/06_filtrado_convolucion/python/2_filtrado_frecuencial.py --output-dir OpenCV/assets/06_filtrado_convolucion
```

Guarda cuatro figuras reproducibles en `OpenCV/assets/06_filtrado_convolucion/`. El ejemplo C++17 y sus comprobaciones se describen en el [README de filtrado y convolución](06_filtrado_convolucion/README.md).

## Matching de descriptores (subapartado 6.3)

Compara vecinos BF, KNN/ratio y cross-check para SIFT y ORB; incluye una escena sintética de patrones repetidos y correlación de plantilla:

```bash
OpenCV/.venv/bin/python OpenCV/16_matching_homografia/python/main.py
cmake -S OpenCV/16_matching_homografia/cpp -B /tmp/cv-6-3
cmake --build /tmp/cv-6-3 --target opencv_16_matching_homografia
/tmp/cv-6-3/opencv_16_matching_homografia /tmp/cv-6-3-cpp
```

Python produce las figuras y el CSV; C++17 produce las imágenes de entrada y métricas equivalentes. El [README de matching](16_matching_homografia/README.md) explica las salidas y aclara que la transformación de referencia solo etiqueta la escena; no hay estimación geométrica hasta 6.4.

## RANSAC y homografía (subapartado 6.4)

Compara la estimación robusta en un plano transformado y en una escena con paralaje; incluye los resultados para SIFT/ORB y un barrido de umbral:

```bash
OpenCV/.venv/bin/python OpenCV/16_matching_homografia/python/4_ransac_homografia.py
cmake -S OpenCV/16_matching_homografia/cpp -B /tmp/cv-6-4
cmake --build /tmp/cv-6-4 --target opencv_16_ransac_homografia
/tmp/cv-6-4/opencv_16_ransac_homografia /tmp/cv-6-4-cpp
```

Python genera las figuras y C++17 las entradas y métricas. El [README del ejemplo](16_matching_homografia/README_6_4.md) explica los casos sintéticos y por qué un match verdadero en otro plano puede ser outlier de la homografía dominante.

## Campo de movimiento y flujo óptico (subapartado 7.1)

Compara sintéticamente traslación, expansión, oclusión, ausencia de textura, problema de apertura y cambio global de iluminación:

```bash
OpenCV/.venv/bin/python OpenCV/17_flujo_optico/python/1_campo_movimiento_flujo.py
cmake -S OpenCV/17_flujo_optico/cpp -B /tmp/cv-7-1
cmake --build /tmp/cv-7-1 --target campo_movimiento_flujo
/tmp/cv-7-1/campo_movimiento_flujo OpenCV/assets/17_flujo_optico
```

Python genera la figura comparativa; C++17 escribe una pareja de entrada con traslación conocida. Ninguno estima flujo: el propósito es reconocer los supuestos y ambigüedades. Consulta el [README del ejemplo 7.1](17_flujo_optico/README_7_1.md).

## Seguimiento disperso Lucas–Kanade (subapartado 7.2)

Sigue esquinas en una secuencia sintética con movimiento suave, rápido y oclusión; contrasta los estados y las nuevas detecciones:

```bash
OpenCV/.venv/bin/python OpenCV/17_flujo_optico/python/2_seguimiento_lucas_kanade.py
cmake -S OpenCV/17_flujo_optico/cpp -B /tmp/cv-7-2
cmake --build /tmp/cv-7-2 --target seguimiento_lucas_kanade
/tmp/cv-7-2/seguimiento_lucas_kanade OpenCV/assets/17_flujo_optico
```

Consulta el [README del ejemplo](17_flujo_optico/README_7_2.md), con comandos, figuras y CSV del ejercicio.

## Flujo óptico denso Farnebäck (subapartado 7.3)

Compara el campo denso con tracks dispersos sobre movimiento sintético conocido y regiones ocluidas:

```bash
OpenCV/.venv/bin/python OpenCV/17_flujo_optico/python/3_flujo_optico_denso.py
cmake -S OpenCV/17_flujo_optico/cpp -B /tmp/cv-7-3
cmake --build /tmp/cv-7-3 --target flujo_optico_denso
/tmp/cv-7-3/flujo_optico_denso /tmp/cv-7-3-cpp
```

Consulta el [README del ejemplo 7.3](17_flujo_optico/README_7_3.md) para interpretar figuras, CSV y cobertura.

## Correspondencia estéreo y mapas de disparidad (subapartado 8.3)

Compara StereoBM y StereoSGBM en un par rectificado con disparidad conocida, regiones de baja textura/repetición y oclusiones:

```bash
OpenCV/.venv/bin/python OpenCV/19_estereo/python/3_correspondencia_estereo.py
cmake -S OpenCV/19_estereo/cpp -B /tmp/cv-8-3
cmake --build /tmp/cv-8-3 --target correspondencia_estereo
/tmp/cv-8-3/correspondencia_estereo OpenCV/assets/19_estereo
```

Consulta el [README del ejemplo 8.3](19_estereo/README_8_3.md) para interpretar escalas, máscaras y métricas.

## Triangulación, profundidad e incertidumbre (subapartado 8.4)

Reproyecta disparidad a 3D con `Q`, triangula puntos aislados y compara el error al perturbar disparidad y calibración:

```bash
OpenCV/.venv/bin/python OpenCV/19_estereo/python/4_triangulacion_y_profundidad.py
cmake -S OpenCV/19_estereo/cpp -B /tmp/cv-8-4
cmake --build /tmp/cv-8-4 --target triangulacion_y_profundidad
/tmp/cv-8-4/triangulacion_y_profundidad OpenCV/assets/19_estereo
```

Consulta el [README del ejemplo 8.4](19_estereo/README_8_4.md) para interpretar unidades, máscaras, métricas y nubes PLY.
