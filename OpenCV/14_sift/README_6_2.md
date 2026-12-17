# Descriptores locales (6.2)

El ejemplo separa descriptor de detector y matching. Usa seis posiciones conocidas de una escena sintética y propaga esas correspondencias a versiones transformadas para medir cuánto cambia el descriptor en el mismo punto. No ejecuta un matcher ni estima correspondencias: esos pasos se estudian en 6.3.

Se comparan SIFT y ORB bajo una rotación de 30°, escala 1,25×, cambio global de brillo/contraste y desenfoque gaussiano (σ=1,4). Posición, escala y orientación del keypoint se actualizan con la transformación conocida. Así se evalúa el descriptor suponiendo que la localización fue correcta; no se mide repetibilidad del detector.

## Ejecutar

El comando Python requiere los bindings de OpenCV 4.x activos. Desde la raíz del repositorio:

```bash
python3 OpenCV/14_sift/python/2_descriptores_locales.py
cmake -S OpenCV/14_sift/cpp -B build/14_sift
cmake --build build/14_sift
./build/14_sift/opencv_14_sift /tmp/cv-6-2-cpp
```

Python produce figuras y CSV en `OpenCV/assets/14_sift/`. C++17 escribe una escena de entrada y métricas equivalentes en la carpeta pasada como argumento; esto permite conservar el CSV generado por Python junto a la figura. Ambos programas aceptan rutas de salida.

## Salidas Python

- `2_Escena_Descriptores.png`: los seis patrones sintéticos usados como entrada.
- `2_Keypoints_Y_Regiones.png`: posiciones, escala aproximada y orientación de los keypoints conocidos.
- `2_Distancia_Bajo_Transformaciones.png`: mediana y rango para seis puntos, con una escala propia por descriptor.
- `2_Keypoint_Region_Descriptor.svg`: esquema conceptual del marco local, los histogramas de gradiente SIFT y los tests binarios BRIEF/ORB.
- `2_metricas_descriptores.csv`: tipo y tamaño del descriptor, distancia utilizada y estadísticas por transformación.

Los valores L2 de SIFT y Hamming de ORB tienen unidades y rangos diferentes: se comparan transformaciones dentro de cada familia, no las alturas entre ambas gráficas. Los seis patrones y las transformaciones son sintéticos; los resultados ilustran esta configuración y no establecen una clasificación universal.
