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

## Subapartado 2.2 — Filtros de ruido y outliers

Los programas generan una pared con zonas muestreadas a distinta densidad, una estructura lineal fina válida y 24 puntos aislados añadidos como ruido. Aplican dos configuraciones de filtro estadístico, dos de filtro de radio y un recorte de región de interés. El CSV informa cuántos puntos de cada clase se conservaron o rechazaron; así se pueden detectar tanto outliers retenidos como geometría válida descartada. No se necesita un dataset externo.

### Python

Desde esta carpeta:

```bash
../../.venv/bin/python 2_filtrar_outliers.py --salida salidas-python
```

### C++

Con el entorno Open3D C++ descrito arriba, configura y compila el nuevo ejecutable:

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build --target filtrar_outliers --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/filtrar_outliers --salida salidas-cpp
```

En cada `*_decision.ply`, los puntos verdes son retenidos por esa configuración y los rojos rechazados. El archivo `*_retenidos.ply` contiene solo la salida filtrada. `2_metricas_filtros.csv` desglosa el resultado por superficie densa, superficie dispersa, estructura fina, outlier inyectado y total. El recorte ROI es una selección espacial explícita, no un detector estadístico de ruido. Los valores elegidos ilustran compromisos de esta escena y no son umbrales universales.
