cmake_minimum_required(VERSION 3.16)
project(orbslam3_ros2)

if(NOT DEFINED ENV{ORB_SLAM3_ROOT})
  message(FATAL_ERROR "Activa Ejercicios/Comun/activar.sh para definir ORB_SLAM3_ROOT")
endif()
if(NOT DEFINED ENV{PANGOLIN_ROOT})
  message(FATAL_ERROR "Activa Ejercicios/Comun/activar.sh para definir PANGOLIN_ROOT")
endif()

set(ORB_SLAM3_ROOT "$ENV{ORB_SLAM3_ROOT}")
set(Pangolin_DIR "$ENV{PANGOLIN_ROOT}/lib/cmake/Pangolin")

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(actuator_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc features2d calib3d highgui)
find_package(Pangolin REQUIRED)

add_executable(orbslam3_node src/orbslam3_node.cpp)
target_compile_features(orbslam3_node PRIVATE cxx_std_17)
target_include_directories(orbslam3_node PRIVATE
  "${ORB_SLAM3_ROOT}"
  "${ORB_SLAM3_ROOT}/include"
  "${ORB_SLAM3_ROOT}/include/CameraModels"
  "${ORB_SLAM3_ROOT}/Thirdparty/Sophus"
  ${OpenCV_INCLUDE_DIRS}
)
ament_target_dependencies(orbslam3_node
  rclcpp sensor_msgs geometry_msgs nav_msgs visualization_msgs cv_bridge message_filters)
target_link_libraries(orbslam3_node
  "${ORB_SLAM3_ROOT}/lib/libORB_SLAM3.so"
  pangolin
  ${OpenCV_LIBS}
)

add_library(gen_tray_pol3 src/lib_tray/src/gen_tray_pol3.cpp)
target_compile_features(gen_tray_pol3 PUBLIC cxx_std_17)
target_include_directories(gen_tray_pol3 PUBLIC src/lib_tray/include)

add_executable(trajectory_force_controller src/control/trajectory_force_controller.cpp)
target_compile_features(trajectory_force_controller PRIVATE cxx_std_17)
target_include_directories(trajectory_force_controller PRIVATE src/lib_tray/include)
ament_target_dependencies(trajectory_force_controller rclcpp nav_msgs geometry_msgs actuator_msgs)
target_link_libraries(trajectory_force_controller gen_tray_pol3 Eigen3::Eigen)

add_executable(ground_truth_adapter src/control/ground_truth_adapter.cpp)
target_compile_features(ground_truth_adapter PRIVATE cxx_std_17)
ament_target_dependencies(ground_truth_adapter rclcpp nav_msgs geometry_msgs)
target_link_libraries(ground_truth_adapter Eigen3::Eigen)
set_target_properties(orbslam3_node PROPERTIES
  BUILD_RPATH "${ORB_SLAM3_ROOT}/lib;$ENV{PANGOLIN_ROOT}/lib"
  INSTALL_RPATH "${ORB_SLAM3_ROOT}/lib;$ENV{PANGOLIN_ROOT}/lib")

install(TARGETS orbslam3_node DESTINATION lib/${PROJECT_NAME})
install(TARGETS trajectory_force_controller DESTINATION lib/${PROJECT_NAME})
install(TARGETS ground_truth_adapter DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config rviz worlds models DESTINATION share/${PROJECT_NAME})
ament_package()
