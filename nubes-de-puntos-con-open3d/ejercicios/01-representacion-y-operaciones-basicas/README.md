# Recursos del apartado 1 — Representación y operaciones básicas

## Subapartado 1.1 — Nube de puntos, atributos y formatos

Los programas generan una esfera unitaria muestreada de forma determinista. Cada punto lleva un color derivado de su posición y una normal radial conocida. Guardan y vuelven a leer la nube en PLY y XYZ para comparar los atributos que conserva Open3D 0.19: el PLY mantiene puntos, colores y normales; el XYZ de este ejemplo almacena únicamente coordenadas. Las comprobaciones comparan cantidad de puntos, presencia de atributos y diferencias numéricas tras la conversión. Las coordenadas de la esfera son sintéticas y no están ligadas a una unidad física.

### Python

Requiere Python 3 y Open3D 0.19 o compatible. Desde esta carpeta:

```bash
python3 1_inspeccionar_nube.py
```

Los archivos se crean en `salidas/`. Para abrir la nube coloreada y dibujar sus normales en el visor:

```bash
python3 1_inspeccionar_nube.py --visualizar
```

### C++

Requiere un compilador C++17, CMake 3.24 o posterior y una instalación de desarrollo de Open3D 0.19 o compatible.

```bash
cmake -S . -B build
cmake --build build --parallel
./build/inspeccionar_nube
```

Si CMake no encuentra Open3D automáticamente, vuelve a configurar indicando su prefijo de instalación: `cmake -S . -B build -DOpen3D_ROOT=/ruta/a/Open3D`.

Para mostrar la nube y las normales:

```bash
./build/inspeccionar_nube --visualizar
```

Ambas implementaciones aceptan `--salida CARPETA` para cambiar el destino de los archivos generados. No necesitan datasets externos.
