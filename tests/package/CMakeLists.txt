# A project that finds the installed library.
cmake_minimum_required(VERSION 3.25)
project(boys_user LANGUAGES CXX)
find_package(boys 6 REQUIRED)
add_executable(user user.cpp)
target_link_libraries(user PRIVATE boys::boys boys::compiled)

if(BOYS_EXPECT_OWN_DEFAULTS)
  target_compile_definitions(user PRIVATE BOYS_EXPECT_OWN_DEFAULTS)
endif()

add_custom_command(TARGET user POST_BUILD COMMAND user)
