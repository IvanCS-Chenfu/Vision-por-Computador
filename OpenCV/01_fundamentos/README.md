# Fundamentos de matrices, píxeles e I/O

Código didáctico asociado al apartado correspondiente de la wiki. Las versiones Python y C++ persiguen el mismo objetivo conceptual; no tienen por qué ser traducciones línea por línea.

## Ejecutar Python

```bash
python3 01_fundamentos/python/main.py
```

## Compilar C++

```bash
cmake -S 01_fundamentos/cpp -B build/01_fundamentos
cmake --build build/01_fundamentos
./build/01_fundamentos/opencv_01_fundamentos
```

> Ajusta los nombres/rutas de entrada descritos en el código. Las imágenes y vídeos seleccionados para la wiki se guardarán en `../assets/01_fundamentos/` cuando se prepare la fase visual.

## Inspeccionar una imagen de 16 bits (subapartado 1.3)

Desde la raíz del repositorio, ejecuta el programa Python con el entorno descrito en [`OpenCV/README.md`](../README.md):

```bash
OpenCV/.venv/bin/python OpenCV/01_fundamentos/python/3_inspeccionar_imagen.py \
  OpenCV/assets/01_fundamentos/3_Entrada_16bits.png \
  OpenCV/assets/01_fundamentos/3_Resultado_8bits.png
```

La entrada sintética tiene tamaño `320 × 240`, tipo `uint16` y rango `[7000, 23024]`. El programa informa dimensiones, canales, tipo y rango, y guarda una conversión lineal `uint8` de rango `[0, 255]`. El archivo de origen no se modifica.

La versión C++ equivalente está en `cpp/3_inspeccionar_imagen.cpp`; usa la instalación de OpenCV C++ disponible en el sistema.

## Medir captura y entrega de cuadros (subapartado 1.4)

El programa [`4_medicion_captura_video.py`](python/4_medicion_captura_video.py) abre una cámara por índice o un archivo de vídeo. Registra el backend, las propiedades informadas, las dimensiones observadas, las lecturas fallidas y los intervalos entre entregas al proceso. El CSV opcional guarda una fila por cuadro.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/01_fundamentos/python/4_medicion_captura_video.py \
  0 --frames 300 --width 1280 --height 720 --fps 30 --csv captura.csv
```

Para recorrer un archivo, sustituye `0` por una ruta de vídeo. En ese caso, el ritmo observado mide la decodificación/lectura y no la frecuencia de captura original. En cámara, los intervalos se toman cuando `read()` devuelve al programa; no sustituyen marcas temporales del sensor.
