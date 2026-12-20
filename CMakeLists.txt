cmake_minimum_required(VERSION 3.10)
project(HUD)

find_package(OpenCV REQUIRED)

add_executable(HUD starkvision1.cpp)

target_link_libraries(HUD ${OpenCV_LIBS})