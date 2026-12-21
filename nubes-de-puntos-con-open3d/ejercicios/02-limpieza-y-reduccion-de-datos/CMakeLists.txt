cmake_minimum_required(VERSION 3.24)
project(voxelizar_nube LANGUAGES CXX)

find_package(Open3D REQUIRED)

add_executable(voxelizar_nube 1_voxelizar_nube.cpp)
target_compile_features(voxelizar_nube PRIVATE cxx_std_17)
target_link_libraries(voxelizar_nube PRIVATE Open3D::Open3D)

add_executable(filtrar_outliers 2_filtrar_outliers.cpp)
target_compile_features(filtrar_outliers PRIVATE cxx_std_17)
target_link_libraries(filtrar_outliers PRIVATE Open3D::Open3D)
