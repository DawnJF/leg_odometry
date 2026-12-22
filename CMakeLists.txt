cmake_minimum_required(VERSION 3.16)
project(g1_leg_odometry VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Threads REQUIRED)
set(EIGEN3_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/.deps/eigen" CACHE PATH "Eigen include directory")
set(UNITREE_SDK2_PATH "$ENV{UNITREE_SDK2_PATH}" CACHE PATH "Unitree C++ SDK path")
set(MUJOCO_PREFIX "$ENV{MUJOCO_PREFIX}" CACHE PATH "MuJoCo package path")

if(NOT UNITREE_SDK2_PATH)
  foreach(candidate "$ENV{HOME}/code/unitree_sdk2" "$ENV{HOME}/unitree_sdk2")
    if(EXISTS "${candidate}/include/unitree/robot/channel/channel_subscriber.hpp")
      set(UNITREE_SDK2_PATH "${candidate}")
      break()
    endif()
  endforeach()
endif()
if(NOT UNITREE_SDK2_PATH)
  message(FATAL_ERROR "Set UNITREE_SDK2_PATH to the Unitree C++ SDK")
endif()

if(NOT MUJOCO_PREFIX)
  foreach(candidate
      "${CMAKE_SOURCE_DIR}/.deps/mujoco"
      "$ENV{HOME}/miniconda3/envs/g1wbc/lib/python3.11/site-packages/mujoco")
    if(EXISTS "${candidate}/include/mujoco/mujoco.h")
      set(MUJOCO_PREFIX "${candidate}")
      break()
    endif()
  endforeach()
endif()
if(NOT MUJOCO_PREFIX)
  message(FATAL_ERROR "Set MUJOCO_PREFIX to the MuJoCo package")
endif()

file(GLOB MUJOCO_LIBRARY_CANDIDATES
  "${MUJOCO_PREFIX}/libmujoco.so*"
  "${MUJOCO_PREFIX}/lib/libmujoco.so*"
)
list(GET MUJOCO_LIBRARY_CANDIDATES 0 MUJOCO_LIBRARY)
set(UNITREE_LIBRARY "${UNITREE_SDK2_PATH}/lib/${CMAKE_SYSTEM_PROCESSOR}/libunitree_sdk2.a")
set(UNITREE_DDS_LIBRARY_DIR "${UNITREE_SDK2_PATH}/thirdparty/lib/${CMAKE_SYSTEM_PROCESSOR}")

add_library(leg_odometry_core
  src/estimator.cpp
  src/io.cpp
  src/udp_sender.cpp
  src/web_ui_server.cpp
)
target_include_directories(leg_odometry_core
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${EIGEN3_INCLUDE_DIR}"
    "${MUJOCO_PREFIX}/include"
)
target_link_libraries(leg_odometry_core PUBLIC "${MUJOCO_LIBRARY}" Threads::Threads)

function(configure_unitree_app target)
  target_include_directories(${target} PRIVATE
    "${UNITREE_SDK2_PATH}/include"
    "${UNITREE_SDK2_PATH}/thirdparty/include"
    "${UNITREE_SDK2_PATH}/thirdparty/include/ddscxx"
    "${UNITREE_SDK2_PATH}/thirdparty/include/ddsc"
  )
  target_link_directories(${target} PRIVATE "${UNITREE_DDS_LIBRARY_DIR}")
  target_link_libraries(${target} PRIVATE "${UNITREE_LIBRARY}" ddscxx ddsc Threads::Threads)
endfunction()

add_executable(g1_leg_odometry src/main.cpp)
target_link_libraries(g1_leg_odometry PRIVATE leg_odometry_core)
configure_unitree_app(g1_leg_odometry)

add_executable(g1_dds_tick_recorder src/dds_tick_recorder.cpp)
configure_unitree_app(g1_dds_tick_recorder)

set(CMAKE_BUILD_RPATH "${MUJOCO_PREFIX};${MUJOCO_PREFIX}/lib;${UNITREE_DDS_LIBRARY_DIR}")
set(CMAKE_INSTALL_RPATH "${MUJOCO_PREFIX};${MUJOCO_PREFIX}/lib;${UNITREE_DDS_LIBRARY_DIR}")

install(TARGETS g1_leg_odometry g1_dds_tick_recorder RUNTIME DESTINATION bin)
install(DIRECTORY resources web DESTINATION share/g1_leg_odometry)
