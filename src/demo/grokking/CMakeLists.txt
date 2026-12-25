# cmake version
cmake_minimum_required(VERSION 3.13...3.22)
# project name
project(grokking)

# add source
set(EXECUTABLE_OUTPUT_PATH ../../../bin)
add_executable(grokking ./main.cpp)
target_link_libraries(grokking PRIVATE deeplearning)
