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

El paquete `orbslam3_ros2` contiene el wrapper C++ delgado, sus seis configuraciones OpenCV, el launch del laboratorio, el bridge, el mundo de la casa, el dron multicóptero y el controlador de trayectoria. No depende del wrapper ROS 2 Foxy del proyecto de referencia; usa los sistemas de multicóptero de Gazebo Harmonic.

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

El dron despega y se mantiene a la altura inicial con el control multicóptero de Gazebo. Para moverlo, selecciona **Publish Point** en la barra de herramientas de RViz y haz clic en el punto de destino del plano. El controlador toma sus coordenadas X/Y, conserva la altura y el yaw actuales y genera una referencia cúbica con velocidad inicial/final nula. Después convierte esa referencia en velocidades corporales; Gazebo calcula actitud, empuje, velocidades de rotor y la respuesta física del modelo. Puedes seleccionar otro punto durante el vuelo para sustituir el destino activo.

La referencia se publica en `/drone/commanded_path`. El punto de RViz debe estar en el fixed frame `casa_orbslam3`; la altura seleccionada en la superficie no se usa. La posición y velocidad para el controlador vienen de `/orbslam3_drone/odometry`, es decir, del ground truth de Gazebo. ORB-SLAM3 procesa a la vez las cámaras y la IMU, pero su estimación no cierra el lazo de control.

`gui:=true` abre el viewer de Pangolin; el laboratorio también abre Gazebo y RViz2. En esta primera integración, MapPoints seguidos, pose y trayectoria se exponen como mensajes ROS (`PointCloud2`, `PoseStamped`, `Path`). La GUI interna muestra más estado del mapa, incluidos keyframes. RViz2 no recibe automáticamente la lista completa de keyframes persistentes del core de ORB-SLAM3.

El dron ya no recibe órdenes `SetEntityPose`. El modelo es dinámico, tiene cuatro enlaces de rotor, y los sistemas `MulticopterMotorModel` y `MulticopterVelocityControl` de Gazebo Harmonic calculan y aplican fuerzas a través de la simulación física. `OdometryPublisher` expone pose y velocidad de ground truth para el controlador y `/tf`. La ruta de ORB-SLAM3 permanece en su propio frame y no se compara geométricamente con world hasta que se implemente y valide un alineamiento entre ambos marcos.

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
- La ruta manual de 1.3 se sustituyó por puntos seleccionados en RViz y movimiento dinámico. Se probaron los seis modos con el nuevo launch; los tres visuales mantuvieron tracking `OK (2)` y alcanzaron el destino.
- En las modalidades visual-inerciales ORB-SLAM3 llega a tracking `OK (2)`, pero durante estas pasadas repite reinicios del mapa por movimiento insuficiente y no queda validado de forma estable. En una ejecución `mono_imu` el proceso terminó en estado 1; `rgbd_imu` informó `not enough acceleration`; `stereo_imu` mantuvo tracking durante la ruta, pero también reinició el mapa repetidamente. Por eso las capturas inerciales documentan el comportamiento observado y no se presentan como validación satisfactoria.
- El wrapper espera ahora que haya dos muestras IMU entre imágenes y descarta pares con timestamps no crecientes antes de llamar a ORB-SLAM3. Esto evita entregar intervalos IMU vacíos al preintegrador durante el arranque; no corrige la excitación insuficiente de la trayectoria.
- El controlador de posición usa odometría de Gazebo como realimentación. El control de velocidad/actitud de Gazebo usa además el estado interno de simulación. El recorrido físico sigue siendo una referencia de laboratorio y no valida navegación basada en la estimación ORB-SLAM3.
- Las ejecuciones con `gui:=false gazebo_gui:=false rviz:=false` permiten repetir pruebas de terminal. El mapa XY de la ruta exterior, calculado a partir de la caja envolvente de la malla, está en `../../Figuras/1_El_Problema_De_Slam_Visual/1_ruta_exterior_house_1.svg`.

## Capturas Pangolin de los seis modos

Cada imagen une las ventanas `Current Frame` y `Map Viewer` de Pangolin capturadas con `gui:=true gazebo_gui:=false rviz:=false`. Las capturas registran la salida observada; no miden precisión ni garantizan que un modo mantenga el tracking con otros movimientos.

| Modo | Resultado observado al terminar la pasada |
|---|---|
| `mono` | `Tracking::OK` (2). |
| `stereo` | `Tracking::OK` (2). |
| `rgbd` | `Tracking::OK` (2). |
| `mono_imu` | Llegó a 2, pero perdió el mapa durante la ruta y acabó en estado 1. No validado. |
| `stereo_imu` | Llegó a 2 durante la ruta; repitió reinicios por movimiento insuficiente. No validado de forma estable. |
| `rgbd_imu` | Reinició el mapa, informó `not enough acceleration` y acabó en estado 1. No validado. |

Las seis capturas están en `../../Figuras/1_El_Problema_De_Slam_Visual/` con nombres `3_<modo>_pangolin.png`.

El modelo de la casa es **House 1**, de Cole Biesemeyer y Nate Koenig, correspondiente a la referencia de Gazebo Fuel indicada en la página del apartado. Se conservan sus recursos de malla y texturas; el SDF se adaptó a la especificación actual y los materiales a PBR para Gazebo Harmonic. Se incluye su licencia CC BY 3.0 en el directorio del modelo.
