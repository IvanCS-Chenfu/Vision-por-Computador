cmake_minimum_required(VERSION 3.16)
project(opencv_09_transformaciones_geometricas LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenCV REQUIRED)
add_executable(opencv_09_transformaciones_geometricas main.cpp)
target_include_directories(opencv_09_transformaciones_geometricas PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(opencv_09_transformaciones_geometricas PRIVATE ${OpenCV_LIBS})

add_executable(transformaciones_coordenadas 1_transformaciones_coordenadas.cpp)
target_include_directories(transformaciones_coordenadas PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(transformaciones_coordenadas PRIVATE ${OpenCV_LIBS})

add_executable(modelo_camara 2_modelo_camara.cpp)
target_include_directories(modelo_camara PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(modelo_camara PRIVATE ${OpenCV_LIBS})

add_executable(calibracion_camara 3_calibracion_camara.cpp)
target_include_directories(calibracion_camara PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(calibracion_camara PRIVATE ${OpenCV_LIBS})

add_executable(pose_pnp 4_pose_pnp.cpp)
target_include_directories(pose_pnp PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(pose_pnp PRIVATE ${OpenCV_LIBS})
