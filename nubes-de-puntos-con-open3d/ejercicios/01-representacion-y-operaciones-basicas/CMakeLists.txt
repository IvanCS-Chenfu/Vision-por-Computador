cmake_minimum_required(VERSION 3.24)
project(inspeccionar_nube LANGUAGES CXX)

find_package(Open3D REQUIRED)

add_executable(inspeccionar_nube 1_inspeccionar_nube.cpp)
target_compile_features(inspeccionar_nube PRIVATE cxx_std_17)
target_link_libraries(inspeccionar_nube PRIVATE Open3D::Open3D)

add_executable(transformaciones_marcos 2_transformaciones_marcos.cpp)
target_compile_features(transformaciones_marcos PRIVATE cxx_std_17)
target_link_libraries(transformaciones_marcos PRIVATE Open3D::Open3D)
