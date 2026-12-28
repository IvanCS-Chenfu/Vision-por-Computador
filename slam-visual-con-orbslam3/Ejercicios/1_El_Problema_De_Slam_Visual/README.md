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

Para mover el dron, selecciona **Publish Point** en la barra de herramientas de RViz y haz clic en el punto de destino del plano. El controlador toma sus coordenadas X/Y, conserva la altura y el yaw actuales y genera con `lib_tray::GenTrayPol3` una referencia cúbica de 10 s con velocidad final nula. El estado real procede de Ground Truth de Gazebo: `ground_truth_adapter` publica la pose y la velocidad lineal y angular en `/sensor/GT/pose` y `/sensor/GT/vel`, ambas expresadas en el frame mundial. El controlador usa esas señales para calcular los errores de posición, velocidad y actitud, calcula fuerza y torque, los distribuye entre los cuatro rotores y publica sus velocidades angulares a Gazebo. Puedes seleccionar otro punto durante el vuelo para sustituir el destino activo. Para ejecutar la ruta de comprobación `(-6,-10,1,90°) → (6,-10,1,90°)`, añade `auto_mission:=true` al launch; cada tramo principal dura 10 s. En los modos con IMU, la excitación inicial actual recorre cuatro destinos en X, Y y altura —`(-8.5,-8.5,0.65)`, `(-9.5,-7.8,0.95)`, `(-8,-9,0.65)` y `(-10,-10,0.55)`— con tramos cúbicos de 3 s. Busca aportar cambios de dirección y aceleración antes de la ruta principal; no se considera garantía de inicialización.

La referencia se publica en `/drone/commanded_path`. El punto de RViz debe estar en el fixed frame `casa_orbslam3`; la altura seleccionada en la superficie no se usa. El adaptador toma la pose de `/orbslam3_drone/odometry`, publicada por el sistema `OdometryPublisher` de Gazebo, y transforma la velocidad del cuerpo al frame mundial antes de publicarla en la interfaz Ground Truth anterior. ORB-SLAM3 procesa a la vez las cámaras y la IMU, pero su estimación no cierra el lazo de control.

`gui:=true` abre el viewer de Pangolin; el laboratorio también abre Gazebo y RViz2. En esta primera integración, MapPoints seguidos, pose y trayectoria se exponen como mensajes ROS (`PointCloud2`, `PoseStamped`, `Path`). La GUI interna muestra más estado del mapa, incluidos keyframes. RViz2 no recibe automáticamente la lista completa de keyframes persistentes del core de ORB-SLAM3.

El dron ya no recibe órdenes `SetEntityPose` ni comandos de velocidad al plugin `MulticopterVelocityControl`. El modelo es dinámico y conserva los sistemas `MulticopterMotorModel` de Gazebo Harmonic. Sus cuatro brazos fijos siguen la geometría del URDF de referencia (0,25 m, radio 0,01 m y separación de 45°); los joints de los motores quedan centrados en sus cilindros, de modo que solo giran los rotores. Su masa total es 1.4 kg; la inercia diagonal agregada es aproximadamente `[0.00803107, 0.00803107, 0.015805] kg·m²`. El controlador adopta los parámetros del proyecto de referencia: `Kp=2`, `Kv=7`, `Kr=0.1`, `Kw=0.1`, brazos de 0.25 m a 45° y constante de momento 0.02. `OdometryPublisher` alimenta la interfaz Ground Truth usada por el control; ORB-SLAM3 procesa las cámaras y la IMU en paralelo sin recibir Ground Truth. La ruta de ORB-SLAM3 permanece en su propio frame y no se compara geométricamente con world hasta que se implemente y valide un alineamiento entre ambos marcos.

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
- La ruta manual de 1.3 se sustituyó por puntos seleccionados en RViz y movimiento dinámico. Con los brazos fijos y los joints de rotor centrados se probaron los seis modos con la trayectoria completa. `mono`, `stereo` y `rgbd` alcanzaron ambos destinos y mantuvieron tracking `OK (2)`. Tras corregir la lectura de `IMU.fastInit`, `stereo_imu` también mantuvo estado 2 durante la misión.
- En `mono_imu`, una corrida capturada anterior recuperó tracking 2, completó ambos destinos y formó 83 keyframes/1907 MapPoints. Con la excitación anterior de dos tramos de 5 s, una repetición del 28-12-2026 registró `Not enough motion for initializing`, `scale too small` y fallos de seguimiento local; acabó en estado 1 al frame 1620 y con `SIGSEGV` al cerrar. Después se probó la excitación actual de cuatro tramos de 3 s y cambios en X, Y y altura. Dos repeticiones tuvieron reinicios iniciales; una también informó `scale too small`. En ambas ORB-SLAM3 recuperó estado 2, mantuvo el tracking hasta los frames 2280 y 2130 respectivamente, llegó a los dos destinos y cerró limpiamente. La excitación mejora la recuperación en estas pruebas, aunque la inicialización todavía no está libre de reinicios ni se ha confirmado en otras condiciones. La corrida capturada de `rgbd_imu` completó ambos destinos con estado 2 y 70 keyframes/2582 MapPoints; un aborto VIBA (`SO3::exp failed`/`NaN`) de una prueba anterior no reapareció durante esa ruta.
- El wrapper descarta imágenes o pares estéreo/RGB-D con timestamps no crecientes antes de llamar a ORB-SLAM3. Para los modos inerciales espera al menos dos muestras IMU entre imágenes, evitando intervalos vacíos en la preintegración. El filtrado ayuda a evitar entradas temporales inválidas; no explica ni elimina por sí solo los fallos de inicialización o cierre observados en algunos modos.
- El controlador C++ realimenta pose y velocidad Ground Truth mediante `/sensor/GT/pose` y `/sensor/GT/vel`, y acciona los motores con `actuator_msgs/msg/Actuators`. En la última repetición `rgbd_imu`, los tramos principales duraron 10 s, se alcanzaron `(-6.10,-9.97,1.00,90°)` y `(5.94,-9.95,1.00,90°)`, y el tracking siguió en estado 2 hasta 1590 frames. Al recibir SIGINT, `orbslam3_node` terminó con `SIGSEGV`. Estos resultados no garantizan la repetibilidad con otras condiciones ni validan navegación basada en la estimación de ORB-SLAM3.
- Las ejecuciones con `gui:=false gazebo_gui:=false rviz:=false` permiten repetir pruebas de terminal. El mapa XY de la ruta exterior, calculado a partir de la caja envolvente de la malla, está en `../../Figuras/1_El_Problema_De_Slam_Visual/1_ruta_exterior_house_1.svg`.

## Capturas Pangolin de los seis modos

La carpeta `../../Figuras/1_El_Problema_De_Slam_Visual/` conserva las seis capturas Pangolin combinadas anteriores y ofrece capturas directas separadas `3_<modo>_camera.png` y `3_<modo>_map.png`. En cada modo, la cámara se capturó en un punto con muchos keypoints verdes y el mapa cerca del final de la trayectoria, con la fachada, puntos y keyframes visibles. Cada pareja corresponde a su propia ejecución y no a un instante común entre sensores.

| Modo | Resultado de las pruebas observadas | Evidencia separada |
|---|---|---|
| `mono` | Tracking 2 y ambos destinos en pruebas anteriores. En una repetición recompilada el 28-12-2026 alcanzó `(-6.12,-9.97,1.00)` y `(5.94,-9.95,1.00)`, con tramos de 10 s y estado 2 hasta 1710 frames. El proceso terminó con `SIGSEGV` al cerrar. | [Current Frame](../../Figuras/1_El_Problema_De_Slam_Visual/3_mono_camera.png) · [Map Viewer final](../../Figuras/1_El_Problema_De_Slam_Visual/3_mono_map_final.png) |
| `stereo` | Completó la ruta con tracking 2 en la prueba anterior. | [Current Frame](../../Figuras/1_El_Problema_De_Slam_Visual/3_stereo_camera.png) · [Map Viewer final](../../Figuras/1_El_Problema_De_Slam_Visual/3_stereo_map_final.png) |
| `rgbd` | Completó la ruta con tracking 2 en la prueba anterior. | [Current Frame](../../Figuras/1_El_Problema_De_Slam_Visual/3_rgbd_camera.png) · [Map Viewer final](../../Figuras/1_El_Problema_De_Slam_Visual/3_rgbd_map_final.png) |
| `mono_imu` | La captura publicada procede de una corrida anterior que recuperó estado 2 y formó 83 keyframes/1907 MapPoints. Con la nueva excitación de cuatro tramos de 3 s hubo dos repeticiones: ambas presentaron reinicios iniciales, recuperaron estado 2 (hasta los frames 2280 y 2130), alcanzaron los dos destinos y cerraron limpiamente. Una repetición con el perfil anterior de dos tramos de 5 s había terminado en estado 1 y `SIGSEGV`. La modificación mejora la recuperación en las pruebas observadas, pero no elimina los reinicios iniciales. | [Current Frame](../../Figuras/1_El_Problema_De_Slam_Visual/3_mono_imu_camera.png) · [Map Viewer final](../../Figuras/1_El_Problema_De_Slam_Visual/3_mono_imu_map_final.png) |
| `stereo_imu` | Tras corregir la lectura de `IMU.fastInit`, alcanzó ambos destinos con tracking 2 en la prueba observada. | [Current Frame](../../Figuras/1_El_Problema_De_Slam_Visual/3_stereo_imu_camera.png) · [Map Viewer final](../../Figuras/1_El_Problema_De_Slam_Visual/3_stereo_imu_map_final.png) |
| `rgbd_imu` | En la repetición capturada alcanzó ambos destinos con tracking 2 y formó 70 keyframes y 2582 MapPoints. No se reprodujo el aborto VIBA durante la trayectoria, pero el cierre terminó con `SIGSEGV`; la causa sigue sin identificar. | [Current Frame](../../Figuras/1_El_Problema_De_Slam_Visual/3_rgbd_imu_camera.png) · [Map Viewer final](../../Figuras/1_El_Problema_De_Slam_Visual/3_rgbd_imu_map_final.png) |

Estas pruebas no miden precisión ni garantizan tracking con otros movimientos. El detalle de errores, correcciones y límites está en la [página de pruebas por modalidad de la Wiki](https://github.com/IvanCS-Chenfu/Vision-por-Computador/wiki/ORB-SLAM3-ROS2-Gazebo-Harmonic#51-prueba-monocular).

El modelo de la casa es **House 1**, de Cole Biesemeyer y Nate Koenig, correspondiente a la referencia de Gazebo Fuel indicada en la página del apartado. Se conservan sus recursos de malla y texturas; el SDF se adaptó a la especificación actual y los materiales a PBR para Gazebo Harmonic. Se incluye su licencia CC BY 3.0 en el directorio del modelo.
