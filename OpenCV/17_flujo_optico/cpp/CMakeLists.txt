cmake_minimum_required(VERSION 3.16)
project(campo_movimiento_flujo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video videoio)

# Se conserva el objetivo mínimo histórico que lee input.mp4.
add_executable(opencv_17_flujo_optico main.cpp)
target_include_directories(opencv_17_flujo_optico PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(opencv_17_flujo_optico PRIVATE ${OpenCV_LIBS})

add_executable(campo_movimiento_flujo 1_campo_movimiento_flujo.cpp)
target_include_directories(campo_movimiento_flujo PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(campo_movimiento_flujo PRIVATE ${OpenCV_LIBS})

add_executable(seguimiento_lucas_kanade 2_seguimiento_lucas_kanade.cpp)
target_include_directories(seguimiento_lucas_kanade PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(seguimiento_lucas_kanade PRIVATE ${OpenCV_LIBS})

add_executable(flujo_optico_denso 3_flujo_optico_denso.cpp)
target_include_directories(flujo_optico_denso PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(flujo_optico_denso PRIVATE ${OpenCV_LIBS})
