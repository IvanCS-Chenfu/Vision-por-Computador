# Descriptores locales: SIFT y ORB (6.2)

Compara SIFT y ORB en seis keypoints conocidos bajo rotación, cambio de escala, modificación global de brillo/contraste y desenfoque. Al propagar posición, escala y orientación con la transformación conocida, el ejemplo aísla el descriptor de los pasos de detección y matching.

## Ejecutar Python

```bash
python3 OpenCV/14_sift/python/2_descriptores_locales.py
```

## Compilar C++

```bash
cmake -S OpenCV/14_sift/cpp -B build/14_sift
cmake --build build/14_sift
./build/14_sift/opencv_14_sift
```

Python produce las figuras y el CSV; C++17 calcula métricas equivalentes y escribe la escena base. Las salidas se guardan en `OpenCV/assets/14_sift/`. El [README 6.2](README_6_2.md) documenta cada resultado y advierte que las distancias L2 y Hamming tienen escalas distintas.
