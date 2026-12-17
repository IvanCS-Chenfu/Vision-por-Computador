# Flujo óptico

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
