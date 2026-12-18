# Correspondencia estéreo y mapas de disparidad (8.3)

El ejemplo crea un par rectificado con disparidad conocida y compara `StereoBM` y `StereoSGBM` con ventanas de 5 y 11 píxeles. La escena incluye una zona uniforme, un patrón repetido, un objeto delante del fondo que produce oclusiones y un objeto fino. La disparidad de referencia permite medir cobertura y error solo donde hay una correspondencia visible conocida.

## Ejecutar Python

Desde la raíz del repositorio:

```bash
python3 OpenCV/19_estereo/python/3_correspondencia_estereo.py
```

En el repositorio de trabajo puede usarse `.venv/bin/python`. Se requieren las dependencias del tema: `opencv-python-headless` y `numpy`.

## Compilar y ejecutar C++17

```bash
cmake -S OpenCV/19_estereo/cpp -B /tmp/cv-8-3
cmake --build /tmp/cv-8-3 --target correspondencia_estereo
/tmp/cv-8-3/correspondencia_estereo OpenCV/assets/19_estereo
```

El argumento final es el directorio de salida. Para trabajar desde el repositorio local, usa la carpeta `Figuras/8_Geometria_Multivista_Estereo_Y_Profundidad` como destino.

## Salidas e interpretación

- `3_comparacion_disparidad.png`: imágenes de entrada, disparidad verdadera, máscara de evaluación, cuatro mapas calculados y sus errores absolutos. Todos los mapas de disparidad comparten la escala de 0 a 32 px; los píxeles inválidos/no puntuables aparecen en negro.
- `3_metricas_disparidad.csv` y `3_metricas_disparidad_cpp.csv`: cobertura sobre las referencias puntuables, error absoluto medio y p90 entre predicciones válidas, y fracción de referencias con error de hasta 1 px.

El resultado sintético sirve para comparar configuraciones bajo condiciones controladas, no para afirmar que un método sea siempre superior. Los píxeles ocluidos no se puntúan como errores de correspondencia: no tienen pareja visible en ambas vistas. Los resultados pueden variar entre versiones y builds de OpenCV.
