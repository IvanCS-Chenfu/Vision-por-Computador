# Dependencias compartidas de ORB-SLAM3

Este directorio contiene las instrucciones para preparar las dependencias comunes a los apartados de ORB-SLAM3. Los clones, builds y prefijos instalados están en `.deps/`, ignorada por Git. En otro equipo se deben repetir los pasos con las versiones fijadas aquí; no se distribuyen binarios locales.

## Entorno objetivo

- Ubuntu del equipo docente, ROS 2 Jazzy y Gazebo Harmonic (Gazebo Sim 8).
- CMake 3.28, GCC 13, OpenCV 4, Eigen3, Pangolin 0.6.
- ROS 2 está instalado fuera del repositorio. Ajusta `ROS_BASE` y `ROS_WS` si sus rutas son distintas.
- Los pasos de `ros_gz` usan las ramas de Jazzy/Harmonic y el código fuente se guarda aquí para no instalar nada del proyecto en `/usr`.

## Componentes y fuentes

| Componente | Fuente fijada | Uso |
|---|---|---|
| ORB-SLAM3 | [UZ-SLAMLab/ORB_SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), commit `4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4` | Biblioteca SLAM y vocabulario ORB. |
| Pangolin | [stevenlovegrove/Pangolin](https://github.com/stevenlovegrove/Pangolin), `v0.6`, commit `dd801d244db3a8e27b7fe8020cd751404aa818fd` | GUI y visualización interna. |
| cv_bridge | [ros-perception/vision_opencv](https://github.com/ros-perception/vision_opencv), rama `jazzy`, commit `5d5809e5d74cab276e6ba192a70d5a162f94a91e` | Conversión de `sensor_msgs/Image` a OpenCV. |
| ros_gz | [gazebosim/ros_gz](https://github.com/gazebosim/ros_gz), rama `ros2`, commit `98b83c5a075f350c143b3b403fc4482ebed180c0` | Bridge de mensajes y servicios entre ROS 2 Jazzy y Gazebo Harmonic. |
| gz_msgs_vendor | [gazebosim/gz_msgs_vendor](https://github.com/gazebosim/gz_msgs_vendor), commit `6016bae281f2196e3522e0d2b0729eed9f4b5402` | Dependencia de mensajes de Gazebo para el bridge. |
| gz_transport_vendor | [gazebosim/gz_transport_vendor](https://github.com/gazebosim/gz_transport_vendor), commit `08755f4005f801863ebb17087c3cc70fd9067164` | Dependencia de transporte de Gazebo para el bridge. |

La tabla documenta los commits usados en el laboratorio. Si se actualizan, también hay que volver a compilar y repetir las pruebas por modalidad.

## Dependencias del sistema

ORB-SLAM3 y Pangolin enlazan con OpenCV, Eigen3, OpenGL, GLEW y bibliotecas X11. `cv_bridge` necesita `vision_opencv` y una instalación ROS 2 completa. `ros_gz_bridge` requiere además los paquetes de mensajes de ROS y `actuator_msgs`, presente en el overlay ROS 2 utilizado aquí. Gazebo Harmonic debe estar instalado y sus bibliotecas disponibles en `LD_LIBRARY_PATH`.

En Ubuntu, instala primero las herramientas de compilación y dependencias disponibles en la distribución del equipo. No ejecutes `sudo make install` para estos proyectos: los prefijos de este material se mantienen dentro de `.deps/`.

## Descargar fuentes

Desde `Ejercicios/Comun`:

```bash
mkdir -p .deps
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git .deps/orbslam3-src
git -C .deps/orbslam3-src checkout 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4

git clone --branch v0.6 --depth 1 --recurse-submodules \
  https://github.com/stevenlovegrove/Pangolin.git .deps/pangolin-src

git clone --branch jazzy --depth 1 \
  https://github.com/ros-perception/vision_opencv.git .deps/vision_opencv
git -C .deps/vision_opencv checkout 5d5809e5d74cab276e6ba192a70d5a162f94a91e

git clone --branch ros2 --depth 1 \
  https://github.com/gazebosim/ros_gz.git .deps/ros_gz-src
git -C .deps/ros_gz-src checkout 98b83c5a075f350c143b3b403fc4482ebed180c0
git clone https://github.com/gazebosim/gz_msgs_vendor.git .deps/gz_msgs_vendor-src
git -C .deps/gz_msgs_vendor-src checkout 6016bae281f2196e3522e0d2b0729eed9f4b5402
git clone https://github.com/gazebosim/gz_transport_vendor.git .deps/gz_transport_vendor-src
git -C .deps/gz_transport_vendor-src checkout 08755f4005f801863ebb17087c3cc70fd9067164
```

ORB-SLAM3 guarda el vocabulario comprimido en `Vocabulary/ORBvoc.txt.tar.gz`. Descomprímelo una sola vez antes de ejecutar el nodo:

```bash
tar -xzf .deps/orbslam3-src/Vocabulary/ORBvoc.txt.tar.gz \
  -C .deps/orbslam3-src/Vocabulary
```

## Compilar Pangolin y ORB-SLAM3

Pangolin 0.6 desactiva aquí captura de vídeo, FFmpeg, Python y ejemplos: las imágenes entran por ROS 2 y Pangolin solo aporta su visualizador. El include forzado de `cstdint` evita un error de compilación de esa revisión con GCC 13.

```bash
cmake -S .deps/pangolin-src -B .deps/pangolin-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/.deps/pangolin-install" \
  -DCMAKE_CXX_FLAGS="-include cstdint" \
  -DBUILD_TESTS=OFF -DBUILD_TOOLS=OFF -DBUILD_EXAMPLES=OFF \
  -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PYPANGOLIN_MODULE=OFF \
  -DBUILD_PANGOLIN_VIDEO=OFF -DBUILD_PANGOLIN_FFMPEG=OFF
cmake --build .deps/pangolin-build --parallel 4
cmake --install .deps/pangolin-build

source activar.sh
cmake -S .deps/orbslam3-src -B .deps/orbslam3-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PANGOLIN_ROOT"
cmake --build .deps/orbslam3-build --parallel 4
```

## Compilar cv_bridge y ros_gz

Compila `cv_bridge` desde la rama Jazzy con CMake hacia un prefijo local. `ros_gz` se compila con `colcon` usando el ROS instalado y el overlay del equipo que contiene `actuator_msgs`:

```bash
source "$ROS_BASE/local_setup.bash"
ROS_WS="/home/chenfu/Instalaciones Realizadas/ROS2Jazzy/ws/install"
export AMENT_PREFIX_PATH="$ROS_WS:${AMENT_PREFIX_PATH:-}"
export CMAKE_PREFIX_PATH="$ROS_WS:${CMAKE_PREFIX_PATH:-}"

cmake -S .deps/vision_opencv/cv_bridge -B .deps/cvbridge-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/.deps/cvbridge-install" \
  -DPYTHON_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
cmake --build .deps/cvbridge-build --parallel 4
cmake --install .deps/cvbridge-build

colcon build \
  --base-paths .deps/ros_gz-src .deps/gz_msgs_vendor-src .deps/gz_transport_vendor-src \
  --build-base .deps/ros_gz-build --install-base .deps/ros_gz-install \
  --merge-install --packages-up-to ros_gz_bridge \
  --cmake-args -Dactuator_msgs_DIR="$ROS_WS/share/actuator_msgs/cmake"
```

La versión de `gz_transport_vendor` fijada arriba declara una versión menor distinta de la biblioteca 13.6 instalada con Harmonic en este equipo. Si CMake lo informa, ajusta `LIB_VER_MINOR` en su `CMakeLists.txt` a `6`, guarda ese cambio localmente y vuelve a compilar. Comprueba siempre que el resto de la API siga siendo compatible.

## Activar y comprobar

```bash
source activar.sh
```

La activación exporta las rutas de ROS 2, ORB-SLAM3, Pangolin, `cv_bridge`, `ros_gz` y Gazebo. Después, entra en `../1_El_Problema_De_Slam_Visual/Gazebo`, compila el paquete y lanza las pruebas siguiendo su `README.md`.

En el equipo de desarrollo se compiló Pangolin y ORB-SLAM3 en prefijos locales, junto con `cv_bridge`, `ros_gz` y el wrapper. El paquete contiene seis perfiles de configuración: mono, estéreo, RGB-D y sus tres variantes con IMU. En la prueba exterior actual, con la trayectoria terminada en x=8,5 m, las seis configuraciones llegaron al estado de tracking 2 durante la observación posterior. Mono+IMU tuvo un reinicio inicial y luego recuperó tracking. En los registros consultados mono creó 185 MapPoints y RGB-D 1101; estos recuentos describen esa ejecución y no son métricas de precisión. El controlador teletransporta el modelo mediante `SetEntityPose`, por lo que la prueba no representa dinámica física de vuelo. El estado de tracking no demuestra por sí solo cierre de bucle ni precisión frente a ground truth.
