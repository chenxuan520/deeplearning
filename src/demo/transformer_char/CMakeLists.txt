# cmake version
cmake_minimum_required(VERSION 3.13...3.22)
# project name
project(transformer_char)

# add source
set(EXECUTABLE_OUTPUT_PATH ../../../bin)
add_executable(transformer_char ./main.cpp)
target_link_libraries(transformer_char PRIVATE deeplearning drawtool)
