# 1.1 El problema de SLAM visual: primer laboratorio

La figura conceptual del apartado está en `../../Figuras/1_El_Problema_De_Slam_Visual/1_deriva_y_correccion_slam.svg`. Este directorio prepara las dependencias comunes y un primer laboratorio con ORB-SLAM3, ROS 2 Jazzy y Gazebo Harmonic.

## Organización

```text
Ejercicios/
├── Comun/                 # Fuentes y prefijos locales de ORB-SLAM3 y dependencias
└── 1_El_Problema_De_Slam_Visual/
    ├── README.md
    └── Gazebo/             # Workspace ROS 2 y paquete orbslam3_ros2
```

`Comun/README.md` contiene los repositorios fuente, commits, instrucciones de compilación y dependencias. Compila el workspace desde `Gazebo`:

```bash
cd Gazebo
source activar.sh
"$COLCON_EXECUTABLE" build --symlink-install
```

El paquete `orbslam3_ros2` contiene el wrapper C++ delgado, sus seis configuraciones OpenCV, el launch del laboratorio, el bridge, el mundo de la casa, el dron sensor, el controlador de trayectoria y el perfil RViz2. No depende del wrapper ROS 2 Foxy del proyecto de referencia; se adaptaron solo ideas de la escena, sensores y ruta con ground truth.

## Lanzar una modalidad

Desde la carpeta `Gazebo`, después de compilar:

```bash
source activar.sh
ros2 launch orbslam3_ros2 lab.launch.py mode:=mono gui:=true
```

Cambia `mode` por cualquiera de estos valores:

| Modo | Entradas de Gazebo/ROS |
|---|---|
| `mono` | `/camera/mono/image_raw` |
| `stereo` | `/camera/left/image_raw`, `/camera/right/image_raw` |
| `rgbd` | `/camera/rgbd/image`, `/camera/rgbd/depth_image` |
| `mono_imu` | monocular e `/camera/imu` |
| `stereo_imu` | estéreo e `/camera/imu` |
| `rgbd_imu` | RGB-D e `/camera/imu` |

`gui:=true` abre el viewer de Pangolin; el laboratorio también abre Gazebo y RViz2. En esta primera integración, MapPoints seguidos, pose y trayectoria se exponen como mensajes ROS (`PointCloud2`, `PoseStamped`, `Path`). La GUI interna muestra más estado del mapa, incluidos keyframes. RViz2 no recibe automáticamente la lista completa de keyframes persistentes del core de ORB-SLAM3.

El controlador mueve el modelo una vez por el tramo exterior `(-10, -10, 1, 90°) → (8.5, -10, 1, 90°)` y se detiene en el extremo final. Tarda 18,5 s (1 m/s). Llama al servicio Gazebo `/world/casa_orbslam3/set_pose`; la pose de referencia se mantiene separada de las mediciones del SLAM y no entra al wrapper. Se comprobó que el bridge publica esa pose en `/tf` (`casa_orbslam3 → orbslam3_drone`). Esta transformación sirve como ground truth para comparar; aún queda capturar y revisar la superposición en RViz2.

## Comprobaciones

```bash
ros2 topic list
ros2 topic hz /camera/mono/image_raw
ros2 topic hz /camera/imu
ros2 topic echo --once /orbslam3/pose
ros2 topic echo --once /orbslam3/tracked_map_points
```

Las últimas dos salidas aparecen cuando el tracker llega al estado de seguimiento válido. Al probar cada modo, comprueba además encoding de depth, timestamps y que los dos streams emparejados pertenecen al mismo instante de captura. El arranque del proceso no basta para dar por correcta una modalidad.

## Estado validado en este equipo

- Pangolin compila, se instala en el prefijo local y se resuelve desde CMake.
- ORB-SLAM3 compila como biblioteca compartida; el vocabulario se carga desde `Comun/.deps/orbslam3-src/Vocabulary/ORBvoc.txt`.
- `cv_bridge` y `ros_gz_bridge` compilan desde sus fuentes fijadas.
- El wrapper C++ carga los seis perfiles YAML y el bridge publica entradas de imagen, profundidad, IMU y reloj. También se recibió una muestra en `/tf` con la pose del modelo en el marco `casa_orbslam3`.
- Los archivos SDF del dron y la casa pasan la comprobación sintáctica local.
- En la repetición documentada para 1.3, el controlador confirmó el final de la misma trayectoria `(8.50, -10.00, 1.00), yaw=90.0°` en los seis modos. El último estado observado al terminar fue `OK (2)` para `mono`, `stereo`, `rgbd` y `stereo_imu`.
- En `mono_imu`, ORB-SLAM3 llegó antes a `OK (2)`, después perdió el mapa y terminó en `NOT_INITIALIZED (1)`. En `rgbd_imu` reinició el mapa, informó `not enough acceleration` y terminó también en estado 1. Las capturas muestran el estado visible de cada ejecución, incluidos estos dos casos.
- El controlador actual actualiza la pose del modelo mediante el servicio `SetEntityPose`; no integra dinámica de vuelo. La pose en TF es ground truth de simulación, no una segunda estimación SLAM ni una medida de aceleración física.
- Las ejecuciones con `gui:=false gazebo_gui:=false rviz:=false` permiten repetir pruebas de terminal. El mapa XY de la ruta exterior, calculado a partir de la caja envolvente de la malla, está en `../../Figuras/1_El_Problema_De_Slam_Visual/1_ruta_exterior_house_1.svg`.

## Capturas Pangolin de los seis modos

Cada imagen une las ventanas `Current Frame` y `Map Viewer` de Pangolin capturadas durante una pasada exterior con `gui:=true gazebo_gui:=false rviz:=false`. Las capturas registran la salida observada; no miden precisión ni garantizan que un modo mantenga el tracking con otros movimientos.

| Modo | Resultado observado al terminar la pasada |
|---|---|
| `mono` | `Tracking::OK` (2). |
| `stereo` | `Tracking::OK` (2). |
| `rgbd` | `Tracking::OK` (2). |
| `mono_imu` | Alcanzó 2 antes de la ruta; después reinició el mapa y terminó en `NOT_INITIALIZED` (1). |
| `stereo_imu` | `Tracking::OK` (2). |
| `rgbd_imu` | Reinició el mapa, informó `not enough acceleration` y terminó en estado 1. |

Las seis capturas están en `../../Figuras/1_El_Problema_De_Slam_Visual/` con nombres `3_<modo>_pangolin.png`.

El modelo de la casa es **House 1**, de Cole Biesemeyer y Nate Koenig, correspondiente a la referencia de Gazebo Fuel indicada en la página del apartado. Se conservan sus recursos de malla y texturas; el SDF se adaptó a la especificación actual y los materiales a PBR para Gazebo Harmonic. Se incluye su licencia CC BY 3.0 en el directorio del modelo.
