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
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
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
set_target_properties(orbslam3_node PROPERTIES
  BUILD_RPATH "${ORB_SLAM3_ROOT}/lib;$ENV{PANGOLIN_ROOT}/lib"
  INSTALL_RPATH "${ORB_SLAM3_ROOT}/lib;$ENV{PANGOLIN_ROOT}/lib")

install(TARGETS orbslam3_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config rviz worlds models DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/trajectory_controller.py DESTINATION lib/${PROJECT_NAME})
ament_package()
