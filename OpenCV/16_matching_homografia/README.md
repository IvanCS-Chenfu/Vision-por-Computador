# Matching y criterios de correspondencia (6.3)

El ejemplo compara cómo se forman y se filtran parejas de descriptores entre dos imágenes. La escena sintética contiene motivos repetidos, una región asimétrica, cambio fotométrico, rotación, escala, oclusión y una transformación afín conocida. Esta verdad de referencia solo etiqueta a posteriori qué matches son compatibles con la transformación generadora: **no se estima una homografía ni se aplica RANSAC**; eso corresponde al 6.4.

Se comparan SIFT con distancia L2 y ORB con Hamming (ORB `WTA_K=2`) usando brute force: vecino más cercano, KNN con ratio test (`τ=0.75`) y cross-check mutuo. El valor de `τ` sirve para esta demostración, no es un umbral universal. Una cuarta salida muestra el límite de `matchTemplate`: la plantilla conserva tamaño y orientación fijos y su respuesta cae ante giro/escala.

## Ejecutar

Desde la raíz de `repo/vision-2d-y-reconstruccion-geometrica`:

```bash
python3 Ejercicios/6_Caracteristicas_Locales_Y_Correspondencias/3_matching_descriptores.py
cmake -S Ejercicios/6_Caracteristicas_Locales_Y_Correspondencias/cpp -B /tmp/cv-6-3
cmake --build /tmp/cv-6-3 --target matching_descriptores
/tmp/cv-6-3/matching_descriptores /tmp/cv-6-3-cpp
```

Python genera las figuras y el CSV; C++17 genera las dos imágenes de entrada y métricas equivalentes. Ambos aceptan una carpeta de salida (Python con `--output-dir`, C++ como primer argumento). Se usa `/tmp/cv-6-3-cpp` para no sobrescribir el CSV Python al comparar versiones distintas de OpenCV. Sin ruta, los programas guardan en la carpeta `Figuras/6_Caracteristicas_Locales_Y_Correspondencias/` del workspace o `OpenCV/assets/16_matching_homografia/` en el layout público.

## Salidas

- `3_Imagen_A.png`, `3_Imagen_B.png`, `3_Imagenes_Entrada.png`: pareja usada y sus cambios controlados.
- `3_Matches_SIFT.png`, `3_Matches_ORB.png`: hasta 24 matches por filtro. El verde indica compatibilidad con la transformación sintética conocida dentro de 6 px; rojo indica que no pasa ese criterio de evaluación.
- `3_Ratio_Y_CrossCheck.svg`: vecinos primero/segundo y condición de mutualidad.
- `3_Correlacion_Plantilla.png`: búsqueda por correlación normalizada en el caso original y tras transformar la imagen.
- `3_metricas_matching.csv`: keypoints, candidatos, correctos/falsos según la referencia sintética, precisión, mediana del ratio aceptado y métricas de plantilla.

En Python 3.12 con OpenCV 4.14.0, el ratio test retuvo 228/711 matches SIFT (114 compatibles) y 272/1212 ORB (177 compatibles). Cross-check retuvo 154 SIFT (109 compatibles) y 350 ORB (211 compatibles). En la plantilla, la correlación máxima bajó de `1.000` a `0.441` tras giro, escala y cambio de luz. Son resultados de una única escena y configuración; no establecen que un filtro o descriptor sea mejor en general.

El error de localización de plantilla compara el centro de la caja devuelta con el centro proyectado de la región original. Tras rotar y escalar, la plantilla continúa siendo cuadrada y de tamaño fijo, por lo que este error es una referencia aproximada, no la coincidencia exacta de los contornos transformados.

La tabla de la wiki explica la relación entre candidatos retenidos y precisión. Para una decisión real hay que considerar el tipo de descriptor, la escena, el coste y la consistencia geométrica posterior.

## RANSAC y homografía entre imágenes (6.4)

El segundo ejemplo estima una homografía para el plano proyectado y para una escena con fondo y objeto cercano. Distingue outliers de una homografía dominante de correspondencias que pueden ser válidas en otro plano.

```bash
OpenCV/.venv/bin/python OpenCV/16_matching_homografia/python/4_ransac_homografia.py
cmake -S OpenCV/16_matching_homografia/cpp -B /tmp/cv-6-4
cmake --build /tmp/cv-6-4 --target opencv_16_ransac_homografia
/tmp/cv-6-4/opencv_16_ransac_homografia /tmp/cv-6-4-cpp
```

Python genera las figuras y el CSV; C++17 escribe entradas y métricas equivalentes. Consulta [README_6_4](README_6_4.md) para interpretar umbrales, salidas y límites. Las imágenes son sintéticas y sus transformaciones conocidas se usan solo como referencia de evaluación.
