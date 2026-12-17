# Detectores de esquinas y puntos clave (6.1)

Los ejemplos Python y C++17 comparan Harris, Shi–Tomasi y FAST sobre una escena sintética de 720×448 píxeles con seis regiones: plana, borde recto, esquina, tablero texturado, tablero desenfocado y ruido. Una máscara limita el análisis al interior de cada región y evita que las etiquetas/contornos de la figura introduzcan detecciones. La imagen sintética se guarda para poder inspeccionar exactamente la entrada.

Harris selecciona máximos locales de su respuesta relativa al máximo de la escena, con separación mínima de 8 píxeles. Shi–Tomasi usa `goodFeaturesToTrack` con `maxCorners=1000` y `minDistance=8`. FAST usa el vecindario 9/16 y supresión de no máximos; no se aplica un límite artificial a la cantidad de keypoints. Se varían cuatro niveles de respuesta/calidad para Harris y Shi–Tomasi, y cuatro umbrales FAST (5, 10, 20, 40).

El ruido se incluye deliberadamente para mostrar que un detector puede devolver muchísimos puntos que no sean útiles. Los recuentos dependen del detector, parámetros y versión de OpenCV. Las semillas hacen reproducible cada implementación, pero los generadores de NumPy y C++ producen muestras distintas; no se espera igualdad exacta de CSV entre lenguajes.

## Ejecutar

El comando Python requiere un entorno con los bindings de OpenCV 4.x activo. Desde la raíz del repositorio:

```bash
python3 OpenCV/13_esquinas/python/1_detectores_puntos.py
cmake -S OpenCV/13_esquinas/cpp -B build/13_esquinas
cmake --build build/13_esquinas
./build/13_esquinas/opencv_13_esquinas
```

Python produce las figuras y el CSV. C++ produce la escena sintética y un CSV equivalente con conteos por detector, celdas espaciales ocupadas y conteos por región. Las figuras se guardan en `OpenCV/assets/13_esquinas/`; Python admite `--output-dir`. C++ admite una carpeta de salida como primer argumento.

## Salidas Python

- `1_Escena_Controlada.png`: entrada sintética con regiones rotuladas.
- `1_Respuestas_Y_Localizaciones.png`: mapas densos de Harris y del menor autovalor de Shi–Tomasi, y puntos seleccionados para los tres detectores.
- `1_Parametros_Cantidad_Cobertura.png`: recuentos y celdas ocupadas al variar el parámetro.
- `1_Tensor_Estructura_Autovalores.svg`: relación entre región plana, borde y esquina.
- `1_FAST_16_Circulo.svg`: 16 muestras y arco contiguo para el test 9/16.
- `1_metricas_detectores.csv`: puntos, celdas 4×4 ocupadas y recuentos por región.

FAST no calcula un mapa denso de respuesta en esta visualización: la columna izquierda muestra la escena y la derecha los puntos que detectó. Una cobertura alta o un recuento grande no garantizan repetibilidad, unicidad ni una buena correspondencia en otra imagen.
