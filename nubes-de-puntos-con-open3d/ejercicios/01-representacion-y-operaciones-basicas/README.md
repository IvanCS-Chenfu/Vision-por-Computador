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

## Subapartado 1.2 — Sistemas de coordenadas y transformaciones

El ejemplo usa una nube asimétrica de cinco puntos en el marco local C y dos transformaciones rígidas: `T_BC` lleva coordenadas de C a B y `T_AB` lleva de B a A. Comprueba que transformar en dos pasos coincide con `T_AC = T_AB @ T_BC`, aplica la inversa para recuperar la nube y verifica que cambiar el orden da otro resultado. La convención es mano derecha, metros y vectores columna.

### Python

Desde esta carpeta:

```bash
../../.venv/bin/python 2_transformaciones_marcos.py
```

Se escriben las nubes antes y después de la transformación y la matriz `T_AC` dentro de `salidas/`. Las aserciones comprueban composición, inversión, ortonormalidad y orientación de la rotación. Para abrir el visor con la nube expresada en A y los marcos A y C:

```bash
../../.venv/bin/python 2_transformaciones_marcos.py --visualizar
```

El visor requiere una sesión gráfica con OpenGL disponible. Las comprobaciones numéricas y la escritura de archivos funcionan sin abrirlo.

### Render PNG sin ventana interactiva

Para generar una imagen con la nube y los ejes en los marcos C, B y A, sin abrir el visor:

```bash
../../.venv/bin/python 2_renderizar_transformaciones.py
```

El script emplea `OffscreenRenderer` y guarda `2_Transformacion_Visualizacion.png` en la carpeta de figuras del apartado. Configura EGL surfaceless antes de importar Open3D; no requiere una sesión X11/Wayland.

### C++

Desde esta carpeta y con el entorno C++ descrito en el [README de Nubes de puntos](../../README.md):

```bash
LIBROOT="$(realpath ../../.deps/libcxx-runtime/usr)"
LIBCXX="$LIBROOT/lib/x86_64-linux-gnu"
OPEN3D="$(realpath ../../.deps/open3d-devel-linux-x86_64-cxx11-abi-0.19.0)"
cmake -S . -B build-transformaciones \
  -DOpen3D_ROOT="$OPEN3D" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L$LIBCXX -Wl,-rpath,$LIBCXX -lc++ -lc++abi -lunwind -Wl,--as-needed"
cmake --build build-transformaciones --target transformaciones_marcos --parallel
LD_LIBRARY_PATH="$LIBCXX:$LIBROOT/lib/llvm-18/lib:$OPEN3D/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./build-transformaciones/transformaciones_marcos
```

Para mostrar la transformación en el visor, añade `--visualizar` al último comando. Ambas versiones generan los mismos nombres de archivo y valores; no requieren datasets externos.

El modo gráfico requiere una sesión con OpenGL disponible. Si se ejecuta en un servidor sin pantalla, usa los comandos sin `--visualizar` para realizar las comprobaciones numéricas.
