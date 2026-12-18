# Recursos del apartado 1 — Representación y operaciones básicas

## Subapartado 1.1 — Nube de puntos, atributos y formatos

Los programas generan una esfera unitaria muestreada de forma determinista. Cada punto lleva un color derivado de su posición y una normal radial conocida. Guardan y vuelven a leer la nube en PLY y XYZ para comparar los atributos que conserva Open3D 0.19: el PLY mantiene puntos, colores y normales; el XYZ de este ejemplo almacena únicamente coordenadas. Las comprobaciones comparan cantidad de puntos, presencia de atributos y diferencias numéricas tras la conversión. Las coordenadas de la esfera son sintéticas y no están ligadas a una unidad física.

### Python

Requiere Python 3 y Open3D 0.19 o compatible. Crea el entorno según el [README de Nubes de puntos](../../README.md). Desde esta carpeta:

```bash
../../.venv/bin/python 1_inspeccionar_nube.py
```

Los archivos se crean en `salidas/`. Para abrir la nube coloreada y dibujar sus normales en el visor:

```bash
../../.venv/bin/python 1_inspeccionar_nube.py --visualizar
```

### C++

Requiere un compilador C++17, CMake 3.24 o posterior y una instalación de desarrollo de Open3D 0.19 o compatible.

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/inspeccionar_nube
```

El paquete de desarrollo y la ruta de `Open3D_ROOT` se describen en el [README de Nubes de puntos](../../README.md).

Para mostrar la nube y las normales:

```bash
./build/inspeccionar_nube --visualizar
```

Ambas implementaciones aceptan `--salida CARPETA` para cambiar el destino de los archivos generados. No necesitan datasets externos.
