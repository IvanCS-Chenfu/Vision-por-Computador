# Campo de movimiento y flujo óptico (7.1)

Este material presenta casos sintéticos para razonar sobre qué puede y qué no puede inferirse del desplazamiento aparente entre cuadros. No implementa Lucas–Kanade ni Farnebäck: el objetivo es examinar los supuestos de brillo y visibilidad, el campo variable, las oclusiones, las regiones sin textura y el problema de apertura antes de usar estimadores.

## Ejecutar Python

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/17_flujo_optico/python/1_campo_movimiento_flujo.py
```

Python genera la figura comparativa y el CSV en `OpenCV/assets/17_flujo_optico/`. Para elegir otra salida, añade `--output-dir /tmp/flujo-7-1-python`.

## Ejecutar C++17

```bash
cmake -S OpenCV/17_flujo_optico/cpp -B /tmp/cv-7-1
cmake --build /tmp/cv-7-1 --target campo_movimiento_flujo
/tmp/cv-7-1/campo_movimiento_flujo OpenCV/assets/17_flujo_optico
```

C++17 genera una pareja de cuadros con traslación sintética conocida y el CSV de escenarios. Python y C++ comparten la tabla conceptual; la figura comparativa detallada la produce Python. No hay estimador de flujo ni métricas de precisión porque el material estudia sus supuestos, no compara algoritmos.

## Salidas

- `1_Escenarios_Flujo_Optico.png`: traslación, expansión, objeto móvil/oclusión, zona sin textura, problema de apertura y cambio global de iluminación.
- `1_escenarios.csv`: lectura prevista de cada caso; `variable`, `ambiguo` e `indeterminado` son etiquetas cualitativas, no mediciones.
- `1_pareja_traslacion.png` (C++): dos cuadros sintéticos separados por 12 px horizontalmente.

Los datos están construidos para aislar conceptos. Un campo de vectores aparente no permite identificar por sí solo si se movió la cámara o un objeto, ni recuperar velocidad 3D.
