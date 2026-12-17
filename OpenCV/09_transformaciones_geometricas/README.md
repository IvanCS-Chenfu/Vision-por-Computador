# Transformaciones afines y proyectivas

Código didáctico asociado al apartado correspondiente de la wiki. Las versiones Python y C++ persiguen el mismo objetivo conceptual; no tienen por qué ser traducciones línea por línea.

## Ejecutar Python

```bash
python3 09_transformaciones_geometricas/python/main.py
```

## Compilar C++

```bash
cmake -S 09_transformaciones_geometricas/cpp -B build/09_transformaciones_geometricas
cmake --build build/09_transformaciones_geometricas
./build/09_transformaciones_geometricas/opencv_09_transformaciones_geometricas
```

## Coordenadas, transformaciones y remuestreo (5.1)

El ejemplo añadido usa una cuadrícula sintética con seis puntos para comparar una transformación afín y una homografía, actualizar coordenadas tras un recorte y una escala, y contrastar la interpolación por vecino cercano y bilineal. Python genera dos figuras; Python y C++17 escriben el mismo CSV de coordenadas y error de composición. La homografía se aplica a un plano y no representa profundidad ni paralaje de una escena 3D.

```bash
python3 09_transformaciones_geometricas/python/1_transformaciones_coordenadas.py
cmake --build build/09_transformaciones_geometricas --target transformaciones_coordenadas
./build/09_transformaciones_geometricas/transformaciones_coordenadas
```

Las figuras y el CSV se guardan en `assets/09_transformaciones_geometricas/`. El [README del ejemplo](README_5_1.md) documenta cada salida y permite elegir otra carpeta para Python.
