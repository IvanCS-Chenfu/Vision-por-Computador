# Recursos del apartado 2 — Limpieza y reducción de datos

## Subapartado 2.1 — Voxelización y muestreo

Los dos programas construyen la misma nube sintética en metros: una superficie muestreada y tres resaltes estrechos de anchura distinta. Aplican voxel downsampling con lados de 0,02, 0,05 y 0,10 m. Guardan la nube original, cada resultado y un CSV con recuento, porcentaje de retención y porcentaje de reducción. Así se observa cómo el parámetro cambia el tamaño de la salida y qué rasgos dejan de estar representados. No necesitan un dataset externo.

### Python

Desde esta carpeta, con el entorno descrito en el [README de Nubes de puntos](../../README.md):

```bash
../../.venv/bin/python 1_voxelizar_nube.py
```

Las nubes PLY y las métricas CSV aparecen en `salidas/`. Para regenerar la comparativa renderizada sin abrir una ventana interactiva:

```bash
../../.venv/bin/python 1_voxelizar_nube.py \
  --salida salidas \
  --figura ../../figuras/02-limpieza-y-reduccion-de-datos/1_Comparativa_Voxelizacion.png
```

El script fija EGL en modo `surfaceless` antes de importar Open3D y usa `OffscreenRenderer`. Las unidades de coordenadas y `voxel_size` son metros.

### C++

Requiere compilador C++17, CMake 3.24 o posterior y el paquete de desarrollo de Open3D indicado en el [README de Nubes de puntos](../../README.md). Desde esta carpeta:

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/voxelizar_nube
```

El ejecutable escribe los mismos archivos y nombres que Python en `salidas/`. Ambos aceptan `--salida CARPETA` para cambiar el destino.
