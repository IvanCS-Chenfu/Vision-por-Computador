# Filtrado, convolución y ruido

Código didáctico asociado al apartado correspondiente de la wiki. Las versiones Python y C++ persiguen el mismo objetivo conceptual; no tienen por qué ser traducciones línea por línea.

## Ejecutar Python

```bash
python3 06_filtrado_convolucion/python/main.py
```

## Compilar C++

```bash
cmake -S 06_filtrado_convolucion/cpp -B build/06_filtrado_convolucion
cmake --build build/06_filtrado_convolucion
./build/06_filtrado_convolucion/opencv_06_filtrado_convolucion
```

> Los esqueletos `main.py` y `cpp/main.cpp` leen `input.jpg`. El ejemplo autónomo del subapartado 3.1 no necesita una imagen externa y guarda sus figuras en `OpenCV/assets/06_filtrado_convolucion/`.

## Ruido y filtrado espacial (subapartado 3.1)

[`1_ruido_filtrado_espacial.py`](python/1_ruido_filtrado_espacial.py) genera ruido gaussiano e impulsivo sobre una escena sintética y compara media, gaussiano, mediana y bilateral. También promedia cinco capturas independientes de una escena estática. Registra RMSE global y sobre una región con barras finas y genera tres figuras con prefijo `1_`.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/06_filtrado_convolucion/python/1_ruido_filtrado_espacial.py --output-dir OpenCV/assets/06_filtrado_convolucion
```

El [ejemplo C++17](cpp/1_ruido_filtrado_espacial.cpp) reproduce las degradaciones, los filtros y las comprobaciones numéricas. Se compila con el proyecto CMake de esta carpeta:

```bash
cmake -S OpenCV/06_filtrado_convolucion/cpp -B /tmp/cv-3-1
cmake --build /tmp/cv-3-1
/tmp/cv-3-1/ruido_filtrado_espacial
```

El RMSE se calcula frente a la escena limpia sintética. Los parámetros no son universales, y el promedio de capturas requiere escena estática, alineación y ruido independiente.

## Filtrado en el dominio frecuencial (subapartado 3.2)

[`2_filtrado_frecuencial.py`](python/2_filtrado_frecuencial.py) visualiza máscaras paso bajo ideal y gaussiana, paso alto y rechazo de banda. Compara los resultados de máscaras frecuenciales con un gaussiano espacial, dibuja el perfil de una arista y contrasta una DFT circular con padding reflejado y filtrado espacial reflejado. Genera cuatro figuras con prefijo `2_`.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/06_filtrado_convolucion/python/2_filtrado_frecuencial.py --output-dir OpenCV/assets/06_filtrado_convolucion
```

El [ejemplo C++17](cpp/2_filtrado_frecuencial.cpp) comprueba RMSE interior, ringing del paso ideal y contaminación del borde opuesto. Se compila con el proyecto CMake de esta carpeta:

```bash
cmake -S OpenCV/06_filtrado_convolucion/cpp -B /tmp/cv-3-2
cmake --build /tmp/cv-3-2
/tmp/cv-3-2/filtrado_frecuencial
```

El padding reflejado modela los bordes de esta demostración. Las métricas se obtienen con una escena sintética y parámetros fijos.

## Contraste y realce de intensidad (subapartado 3.3)

[`3_realce_intensidad.py`](python/3_realce_intensidad.py) crea una escena BGR reproducible con iluminación desigual, textura, una zona roja y un parche plano ruidoso. Compara estiramiento lineal por percentiles, gamma, igualación global, CLAHE sobre el canal L* de CIELAB e igualación independiente de canales BGR. Guarda tres figuras: comparativa de resultados, curvas de transferencia e histogramas normalizados por su propio máximo; informa rango P2-P98, saturación, desviación del parche y cambio medio de matiz.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/06_filtrado_convolucion/python/3_realce_intensidad.py --output-dir OpenCV/assets/06_filtrado_convolucion
```

El [ejemplo C++17](cpp/3_realce_intensidad.cpp) compara las mismas transformaciones y registra métricas equivalentes por consola.

```bash
cmake -S OpenCV/06_filtrado_convolucion/cpp -B /tmp/cv-3-3
cmake --build /tmp/cv-3-3
/tmp/cv-3-3/realce_intensidad
```

Los generadores aleatorios de Python y C++ son distintos; se esperan tendencias similares, no valores idénticos. Las métricas describen esta escena sintética y no son criterios universales de calidad.

## Subapartado 3.4 — Derivadas, gradientes y detección de bordes

`4_gradientes_bordes.py` genera una escena con formas de distintas orientaciones y contrastes, detalle fino y un parche uniforme con ruido. Visualiza Sobel `Ix/Iy` con signo, magnitud y dirección del gradiente, Laplaciana antes y después de suavizar, y contornos de referencia. Compara 9 salidas de Canny al variar el suavizado gaussiano y los umbrales. Informa precisión, recall y F1 frente a la máscara sintética con tolerancia de 2 px y el porcentaje de píxeles detectados en el parche uniforme.

Desde la raíz de este apartado:

```bash
../../.venv/bin/python 4_gradientes_bordes.py
```

La versión C++17 calcula los rangos con signo de las derivadas, ejecuta las mismas nueve combinaciones e informa las métricas. Puede recibir una desviación de ruido distinta como argumento:

```bash
cmake -S cpp -B /tmp/cv-3-4
cmake --build /tmp/cv-3-4
/tmp/cv-3-4/gradientes_bordes
/tmp/cv-3-4/gradientes_bordes 10
```

Las figuras se producen con Python. Las dos versiones usan ruido determinista, pero generadores distintos; sus métricas no tienen que coincidir. Las medidas son diagnósticos de esta escena rasterizada, no una recomendación universal para datos reales.
