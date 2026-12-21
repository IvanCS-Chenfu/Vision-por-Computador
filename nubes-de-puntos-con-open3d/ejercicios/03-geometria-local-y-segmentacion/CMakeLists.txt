cmake_minimum_required(VERSION 3.24)
project(estimar_normales LANGUAGES CXX)

find_package(Open3D REQUIRED)

add_executable(estimar_normales 1_estimar_normales.cpp)
target_compile_features(estimar_normales PRIVATE cxx_std_17)
target_link_libraries(estimar_normales PRIVATE Open3D::Open3D)

add_executable(segmentar_plano_ransac 2_segmentar_plano_ransac.cpp)
target_compile_features(segmentar_plano_ransac PRIVATE cxx_std_17)
target_link_libraries(segmentar_plano_ransac PRIVATE Open3D::Open3D)
