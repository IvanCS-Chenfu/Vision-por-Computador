# Recursos del apartado 3 — Geometría local y segmentación

## Subapartado 3.1 — Vecindarios y normales

Los programas generan la misma esquina sintética de dos planos perpendiculares. Una zona del suelo tiene separación de 2 cm y otra de 4 cm; se añade una perturbación pequeña y determinista a las coordenadas. Las normales verdaderas de ambas caras se conocen, por lo que se puede medir el error angular de las estimadas. Cada implementación usa búsqueda híbrida con `max_nn=60` y radios de 0,05, 0,10 y 0,20 m; después orienta las normales hacia una cámara sintética conocida.

### Python

Desde esta carpeta y con el entorno del [README de Nubes de puntos](../../README.md):

```bash
../../.venv/bin/python 1_estimar_normales.py --salida salidas-python
```

Para generar la comparación renderizada de los tres radios, sin ventana interactiva:

```bash
../../.venv/bin/python 1_estimar_normales.py \
  --salida salidas-python \
  --figura ../../figuras/03-geometria-local-y-segmentacion/1_Comparativa_Radios_Normales.png
```

`OffscreenRenderer` utiliza EGL en modo `surfaceless`. En cada PLY, los colores RGB muestran el valor absoluto de las componentes de las normales; el archivo conserva también el vector normal. `1_metricas_normales.csv` contiene el número de normales válidas y el error angular medio, mediano y percentil 90 frente a la normal sintética, desglosados por cara y banda próxima a la arista.

### C++

Requiere compilador C++17, CMake 3.24 o posterior y el paquete de desarrollo de Open3D descrito en el [README de Nubes de puntos](../../README.md). Desde esta carpeta:

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/estimar_normales --salida salidas-cpp
```

Ambas versiones producen PLY y CSV con los mismos nombres. No se necesitan datos externos. Las métricas cuantifican esta geometría sintética; no seleccionan un radio universal para nubes reales.
