# cmake version
cmake_minimum_required(VERSION 3.13...3.22)
# project name
project(looped_transformer)

# add source
set(EXECUTABLE_OUTPUT_PATH ../../../bin)
add_executable(looped_transformer ./main.cpp)
target_link_libraries(looped_transformer PRIVATE deeplearning)
