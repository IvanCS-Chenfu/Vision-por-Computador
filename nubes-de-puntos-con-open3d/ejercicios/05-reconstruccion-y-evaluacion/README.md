# Fusión de capturas y superficies

El ejemplo parte de dos capturas parciales sintéticas. La segunda se genera en otro marco y se transforma a un marco común usando una pose conocida. Esa pose se proporciona para aislar el objetivo de este subapartado: fusionar capturas ya registradas; la estimación de la pose se estudia en 4.2.

La acumulación conserva los 1.674 puntos, incluidos los duplicados de la zona compartida. Después se aplica un voxel de 0,035 m para reducir densidad y se estiman normales. *Ball Pivoting* (BPA) construye triángulos usando radios de 0,045, 0,065 y 0,090 m. Los parámetros se han elegido para el espaciado de esta escena sintética; no son valores generales. La malla representa una superficie estimada y no elimina los límites de cobertura ni los artefactos.

Las dos versiones generan exactamente las mismas nubes PLY y los mismos recuentos en CSV. En Open3D 0.19 el ejemplo produce 884 puntos en A, 790 en B, 1.674 al acumular, 679 tras la voxelización y 1.239 triángulos BPA. La geometría de malla generada también coincide entre Python y C++ en esta compilación.

## Python

Desde esta carpeta, con el entorno descrito en el [README de Nubes de puntos](../../README.md):

```bash
../../.venv/bin/python 3_fusionar_capturas_y_reconstruir_superficie.py \
  --salida salidas-fusion \
  --figura ../../figuras/05-reconstruccion-y-evaluacion/3_Comparativa_Fusion_Superficie.png
```

El programa escribe capturas y nube fusionada en PLY, la malla BPA en PLY y los recuentos en CSV. `OffscreenRenderer` genera la comparativa sin abrir una ventana.

## C++17

Desde esta carpeta, con Open3D C++ 0.19 y el runtime local preparado según el [README de Nubes de puntos](../../README.md):

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/3_fusionar_capturas_y_reconstruir_superficie --salida salidas-fusion-cpp
```

La salida C++ incluye las mismas nubes, malla y CSV. La figura se genera con la versión Python.

## Interpretación

`3_metricas_fusion.csv` registra el número de puntos y triángulos en cada etapa, no una medida de exactitud de la superficie. La escena no procede de un sensor y la transformación entre capturas es conocida. TSDF no se implementa aquí: su integración requiere imágenes RGB-D, intrínsecos y poses por cuadro.
