# Recursos del apartado 4 — Descriptores y registro de nubes

## Subapartado 4.1 — Características locales y correspondencias 3D

Las implementaciones crean dos capturas de una superficie irregular: 884 puntos en el origen y una captura destino de 790 puntos que comparte 720 identificadores y contiene 70 distractores. La segunda captura aplica una rotación y traslación conocidas y un ruido pequeño. La pose solo se usa para formar la escena y evaluar los pares verdaderos; los descriptores y matches no reciben esa transformación.

Las nubes ya están muestreadas a una separación aproximada de 3 cm. Para este ejemplo pequeño no se aplica voxelización adicional, de modo que las etiquetas sintéticas sigan asociadas a puntos individuales. Se estiman normales con radio de 0,09 m y FPFH con radio de 0,18 m, con un máximo de 40 y 100 vecinos respectivamente. Estos radios se relacionan con el espaciado de esta escena y no son valores universales.

Los programas comparan el vecino FPFH más cercano para cada punto con el filtro combinado de correspondencia mutua y prueba de razón (`d1 / d2 < 0,8`). La precisión cuenta qué proporción de las candidatas une identificadores compartidos correctos; el recall indica qué fracción de los puntos compartidos recupera. No estiman ni aplican la pose: ese paso se estudia en 4.2.

### Python

Desde esta carpeta y con el entorno del [README de Nubes de puntos](../../README.md):

```bash
../../.venv/bin/python 1_calcular_fpfh_correspondencias.py --salida salidas-fpfh
```

Para generar la comparación de correspondencias con `OffscreenRenderer`, sin abrir una ventana:

```bash
../../.venv/bin/python 1_calcular_fpfh_correspondencias.py \
  --salida salidas-fpfh \
  --figura ../../figuras/04-descriptores-y-registro-de-nubes/1_Comparativa_Correspondencias_FPFH.png
```

### C++17

Con el paquete Open3D C++ descrito en el [README de Nubes de puntos](../../README.md), desde esta carpeta:

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/1_calcular_fpfh_correspondencias --salida salidas-fpfh-cpp
```

Ambas versiones producen `1_correspondencias.csv` (vecino más cercano, distancias, razón, mutualidad, selección y etiqueta sintética), `1_metricas_correspondencias.csv` y PLY de origen y destino. `1_nube_origen_decisiones.ply` colorea verde los matches retenidos y correctos, rojo los retenidos falsos y gris los rechazados. El color de acierto se añade después del filtrado, solo para evaluar esta escena sintética.

En Open3D 0.19, ambas implementaciones generan resultados idénticos: el vecino más cercano propone 884 pares, de los que 450 son correctos (precisión 0,509; recall 0,625). El filtro mutuo con razón menor que 0,8 conserva 468, de los que 418 son correctos (precisión 0,893; recall 0,581). En este caso la precisión mejora a costa de reducir ligeramente el recall. El resultado depende de la geometría, los radios y la densidad de la nube.

## Subapartado 4.2 — Registro global, RANSAC e ICP

El código reproduce las dos capturas parciales de 4.1: 884 puntos de origen, 720 puntos compartidos en el destino y 70 distractores. La transformación verdadera conocida sirve para medir el error de pose. Se reducen las nubes con voxel de 0,03 m, se estiman normales y FPFH, y RANSAC global usa `ransac_n=3`, distancia de 0,045 m, un chequeo de aristas con similitud 0,9 y un chequeo de distancia. Se fija la semilla y se ejecutan hasta 10 000 iteraciones (`confidence=1.0`) sin parada temprana por confianza.

Desde la transformación global se ejecuta ICP point-to-point y point-to-plane en dos etapas: nubes reducidas con umbral de 0,06 m, y nubes completas con umbral de 0,025 m. También se evalúa ICP desde la identidad, deliberadamente alejada de la pose real. Todas las etapas se evalúan sobre las nubes completas con el mismo umbral de 0,03 m. Así se comparan `fitness`, RMSE de inliers, correspondencias y error de rotación/traslación frente a la pose verdadera.

### Python

Desde esta carpeta:

```bash
../../.venv/bin/python 2_registrar_nubes_ransac_icp.py --salida salidas-registro
```

Para generar la comparativa con `OffscreenRenderer`, sin abrir una ventana:

```bash
../../.venv/bin/python 2_registrar_nubes_ransac_icp.py \
  --salida salidas-registro \
  --figura ../../figuras/04-descriptores-y-registro-de-nubes/2_Comparativa_Registro_CoarseFine.png
```

### C++17

Con el paquete Open3D C++ descrito en el [README de Nubes de puntos](../../README.md), desde esta carpeta:

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build --target 2_registrar_nubes_ransac_icp --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/2_registrar_nubes_ransac_icp --salida salidas-registro-cpp
```

Cada ejecución guarda un CSV de métricas, otro con matrices 4×4 por etapa, la nube destino y una nube origen transformada por cada pose. La evaluación desde identidad tiene cero correspondencias y RMSE cero; ese cero no significa alineamiento perfecto, sino que no hay inliers que medir. En la ejecución validada, las métricas y transformaciones de Python/C++ coinciden: RANSAC global da `fitness=0,819`, RMSE `0,01730 m` y error de pose `1,730°`/`0,05680 m`; point-to-plane llega a `fitness=0,839`, RMSE `0,00458 m` y error de pose `0,016°`/`0,00010 m`. RANSAC es estocástico y puede seleccionar otra hipótesis en otra ejecución incluso con la semilla fijada; interpreta las métricas como resultados de una corrida, no como constantes del algoritmo. No es una garantía para nubes reales.
