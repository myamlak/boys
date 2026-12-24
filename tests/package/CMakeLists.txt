# A project that finds the installed library.
cmake_minimum_required(VERSION 3.25)
project(boys_user LANGUAGES CXX)
find_package(boys 6 REQUIRED)
add_executable(user user.cpp)
target_link_libraries(user PRIVATE boys::boys boys::compiled)
add_custom_command(TARGET user POST_BUILD COMMAND user)
