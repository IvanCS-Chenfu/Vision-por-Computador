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

## Diagnosticar el registro

El segundo ejercicio reutiliza la geometría sintética de 4.1/4.2 y evalúa tres situaciones sin ejecutar otro registro: transformación conocida, transformación identidad incorrecta y una captura fuente recortada a una zona común pequeña. Al mantener las poses controladas, se puede estudiar la evaluación sin depender de la variabilidad de RANSAC.

Se comparan umbrales de 0,015, 0,030 y 0,060 m. Para cada uno se miden correspondencias, cobertura y RMSE en las direcciones origen→destino y destino→origen. También se guardan mediana y percentil 90 de las distancias al vecino más cercano. El RMSE queda vacío en el CSV cuando no hay correspondencias; Open3D devuelve cero en ese caso, pero ese cero no mide una alineación. El error de pose se calcula frente a la transformación verdadera conocida.

Los PLY del origen colorean cada punto por su residuo al destino con el umbral de 0,030 m: verde hasta la mitad del umbral, amarillo hasta el umbral y rojo por encima. La figura PNG muestra los tres escenarios sin abrir una ventana. El CSV por punto contiene distancias en ambas direcciones; el CSV de métricas permite ver la sensibilidad al umbral.

### Python

Desde esta carpeta:

```bash
../../.venv/bin/python 4_diagnosticar_registro_y_residuos.py \
  --salida salidas-diagnostico \
  --figura ../../figuras/05-reconstruccion-y-evaluacion/4_Comparativa_Diagnostico_Registro.png
```

### C++17

Desde esta carpeta y con Open3D C++ preparado como se indica arriba:

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build/4_diagnosticar_registro_y_residuos --salida salidas-diagnostico-cpp
```

Python y C++ usan la misma geometría, casos, umbrales y métricas. La figura se genera con Python.

## Interpretación

`3_metricas_fusion.csv` registra el número de puntos y triángulos en cada etapa, no una medida de exactitud de la superficie. La escena no procede de un sensor y la transformación entre capturas es conocida. TSDF no se implementa aquí: su integración requiere imágenes RGB-D, intrínsecos y poses por cuadro.
