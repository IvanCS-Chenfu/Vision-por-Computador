# Flujo óptico

Los archivos `python/main.py` y `cpp/main.cpp` conservan una demostración mínima que lee `input.mp4`. Para el ejercicio reproducible 7.2 con secuencia sintética, estado por punto, pérdidas y redetección, usa los archivos `2_seguimiento_lucas_kanade.py` y `2_seguimiento_lucas_kanade.cpp` descritos abajo.

Código didáctico asociado al apartado correspondiente de la wiki. Las versiones Python y C++ persiguen el mismo objetivo conceptual; no tienen por qué ser traducciones línea por línea.

## Ejecutar Python

```bash
python3 17_flujo_optico/python/main.py
```

## Compilar C++

```bash
cmake -S 17_flujo_optico/cpp -B build/17_flujo_optico
cmake --build build/17_flujo_optico
./build/17_flujo_optico/opencv_17_flujo_optico
```

> Ajusta los nombres/rutas de entrada descritos en el código. Las imágenes y vídeos seleccionados para la wiki se guardarán en `../assets/17_flujo_optico/` cuando se prepare la fase visual.

## Ejemplo conceptual 7.1 — Campo de movimiento y flujo óptico

Consulta el [README del ejemplo 7.1](README_7_1.md) para interpretar los casos sintéticos. Genera seis situaciones de brillo/visibilidad y una pareja de cuadros con desplazamiento conocido; el código no implementa un estimador.

Desde la raíz del repositorio:

```bash
OpenCV/.venv/bin/python OpenCV/17_flujo_optico/python/1_campo_movimiento_flujo.py
cmake -S OpenCV/17_flujo_optico/cpp -B /tmp/cv-7-1
cmake --build /tmp/cv-7-1 --target campo_movimiento_flujo
/tmp/cv-7-1/campo_movimiento_flujo OpenCV/assets/17_flujo_optico
```

Python genera la figura comparativa y C++17 produce la pareja de entrada. Ambos escriben la misma tabla conceptual en `OpenCV/assets/17_flujo_optico/`.

## Ejercicio 7.2 — Lucas–Kanade disperso

Genera una secuencia sintética con cambios de velocidad y oclusión, sigue esquinas por cuadros, comprueba los tracks y redetecta puntos cuando quedan pocos. Consulta el [README 7.2](README_7_2.md) para interpretar figuras y CSV.

```bash
OpenCV/.venv/bin/python OpenCV/17_flujo_optico/python/2_seguimiento_lucas_kanade.py
cmake -S OpenCV/17_flujo_optico/cpp -B /tmp/cv-7-2
cmake --build /tmp/cv-7-2 --target seguimiento_lucas_kanade
/tmp/cv-7-2/seguimiento_lucas_kanade OpenCV/assets/17_flujo_optico
```

Python genera las figuras y ambos programas producen resumen y eventos CSV. Los recuentos pueden variar ligeramente entre builds de OpenCV.

## Ejercicio 7.3 — Farnebäck denso

Compara un campo denso y tracks Lucas–Kanade sobre una traslación conocida y un objeto móvil con oclusión. Python genera las figuras HSV, los mapas de error y las métricas; C++17 calcula los errores para Farnebäck y Lucas–Kanade.

```bash
OpenCV/.venv/bin/python OpenCV/17_flujo_optico/python/3_flujo_optico_denso.py
cmake -S OpenCV/17_flujo_optico/cpp -B /tmp/cv-7-3
cmake --build /tmp/cv-7-3 --target flujo_optico_denso
/tmp/cv-7-3/flujo_optico_denso /tmp/cv-7-3-cpp
```

Las figuras Python y el CSV se guardan en `OpenCV/assets/17_flujo_optico/`; la ejecución C++ escribe su CSV en `/tmp/cv-7-3-cpp` para conservar por separado los resultados de ese build. El [README 7.3](README_7_3.md) explica máscaras, escala visual y métricas.
