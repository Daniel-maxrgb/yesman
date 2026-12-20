cmake_minimum_required(VERSION 3.10)
project(yesman LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(yesman src/main.cpp)

target_include_directories(yesman PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(yesman PRIVATE ${OpenCV_LIBS})