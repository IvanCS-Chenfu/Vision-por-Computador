cmake_minimum_required(VERSION 3.16)
project(opencv_06_filtrado_convolucion LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenCV REQUIRED)
add_executable(opencv_06_filtrado_convolucion main.cpp)
target_include_directories(opencv_06_filtrado_convolucion PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(opencv_06_filtrado_convolucion PRIVATE ${OpenCV_LIBS})

add_executable(ruido_filtrado_espacial 1_ruido_filtrado_espacial.cpp)
target_include_directories(ruido_filtrado_espacial PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ruido_filtrado_espacial PRIVATE ${OpenCV_LIBS})

add_executable(filtrado_frecuencial 2_filtrado_frecuencial.cpp)
target_include_directories(filtrado_frecuencial PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(filtrado_frecuencial PRIVATE ${OpenCV_LIBS})

add_executable(realce_intensidad 3_realce_intensidad.cpp)
target_include_directories(realce_intensidad PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(realce_intensidad PRIVATE ${OpenCV_LIBS})

add_executable(gradientes_bordes 4_gradientes_bordes.cpp)
target_include_directories(gradientes_bordes PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(gradientes_bordes PRIVATE ${OpenCV_LIBS})
