# Estéreo, disparidad y profundidad

Recursos del apartado de geometría estéreo de la [wiki de Visión 2D](https://github.com/IvanCS-Chenfu/Vision-por-Computador/wiki/Vision-2D-movimiento-y-estereo#83-correspondencia-estereo-y-mapas-de-disparidad).

## Calibración estéreo y rectificación (8.2)

El ejemplo genera cámaras y un tablero sintéticos con parámetros conocidos, calibra el par, rectifica una captura sincronizada y mide la alineación epipolar. El [README de 8.2](README_8_2.md) explica el flujo, las salidas y los límites de la demostración.

Desde la raíz del repositorio, ejecuta Python con `opencv-python-headless` y `numpy` instalados:

```bash
python3 OpenCV/19_estereo/python/2_calibracion_estereo.py
```

Para compilar el ejemplo C++17:

```bash
cmake -S OpenCV/19_estereo/cpp -B /tmp/cv-8-2
cmake --build /tmp/cv-8-2 --target calibracion_estereo
/tmp/cv-8-2/calibracion_estereo OpenCV/assets/19_estereo
```

Ambas implementaciones escriben sus resultados en `OpenCV/assets/19_estereo/`; los CSV distinguen el lenguaje y el build de OpenCV.

## Correspondencia estéreo y mapas de disparidad (8.3)

El ejemplo sintetiza un par rectificado con disparidad conocida y compara StereoBM/StereoSGBM en una región uniforme, un patrón repetido, oclusiones y un objeto fino. La [explicación y comandos del ejemplo 8.3](README_8_3.md) detallan las métricas de cobertura/error y sus límites.
