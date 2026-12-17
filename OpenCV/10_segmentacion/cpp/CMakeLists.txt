cmake_minimum_required(VERSION 3.16)
project(opencv_10_segmentacion LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenCV REQUIRED)
add_executable(opencv_10_segmentacion main.cpp)
target_include_directories(opencv_10_segmentacion PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(opencv_10_segmentacion PRIVATE ${OpenCV_LIBS})

add_executable(umbralizacion 1_umbralizacion.cpp)
target_include_directories(umbralizacion PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(umbralizacion PRIVATE ${OpenCV_LIBS})

add_executable(segmentacion_regiones 2_segmentacion_regiones.cpp)
target_include_directories(segmentacion_regiones PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(segmentacion_regiones PRIVATE ${OpenCV_LIBS})

add_executable(componentes_contornos_hough 3_componentes_contornos_hough.cpp)
target_include_directories(componentes_contornos_hough PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(componentes_contornos_hough PRIVATE ${OpenCV_LIBS})

add_executable(morfologia_matematica 4_morfologia_matematica.cpp)
target_include_directories(morfologia_matematica PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(morfologia_matematica PRIVATE ${OpenCV_LIBS})

add_executable(descriptores_forma_region 5_descriptores_forma_region.cpp)
target_include_directories(descriptores_forma_region PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(descriptores_forma_region PRIVATE ${OpenCV_LIBS})
