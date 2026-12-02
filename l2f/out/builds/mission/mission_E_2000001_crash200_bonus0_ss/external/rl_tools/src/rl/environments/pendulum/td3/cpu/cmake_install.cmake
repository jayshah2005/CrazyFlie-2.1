# Install script for directory: /Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/external/rl_tools/src/rl/environments/pendulum/td3/cpu

# Set the install prefix
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
  set(CMAKE_INSTALL_PREFIX "/usr/local")
endif()
string(REGEX REPLACE "/$" "" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")

# Set the install configuration name.
if(NOT DEFINED CMAKE_INSTALL_CONFIG_NAME)
  if(BUILD_TYPE)
    string(REGEX REPLACE "^[^A-Za-z0-9_]+" ""
           CMAKE_INSTALL_CONFIG_NAME "${BUILD_TYPE}")
  else()
    set(CMAKE_INSTALL_CONFIG_NAME "Release")
  endif()
  message(STATUS "Install configuration: \"${CMAKE_INSTALL_CONFIG_NAME}\"")
endif()

# Set the component getting installed.
if(NOT CMAKE_INSTALL_COMPONENT)
  if(COMPONENT)
    message(STATUS "Install component: \"${COMPONENT}\"")
    set(CMAKE_INSTALL_COMPONENT "${COMPONENT}")
  else()
    set(CMAKE_INSTALL_COMPONENT)
  endif()
endif()

# Is this installation the result of a crosscompile?
if(NOT DEFINED CMAKE_CROSSCOMPILING)
  set(CMAKE_CROSSCOMPILING "FALSE")
endif()

# Set path to fallback-tool for dependency-resolution.
if(NOT DEFINED CMAKE_OBJDUMP)
  set(CMAKE_OBJDUMP "/usr/bin/objdump")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/rl_tools/bin" TYPE EXECUTABLE FILES "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/src/rl/environments/pendulum/td3/cpu/rl_environments_pendulum_td3_training_bare")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_bare" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_bare")
    execute_process(COMMAND /usr/bin/install_name_tool
      -delete_rpath "/opt/homebrew/lib"
      "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_bare")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" -u -r "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_bare")
    endif()
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/rl_tools/bin" TYPE EXECUTABLE FILES "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/src/rl/environments/pendulum/td3/cpu/rl_environments_pendulum_td3_training_standalone")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_standalone" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_standalone")
    execute_process(COMMAND /usr/bin/install_name_tool
      -delete_rpath "/opt/homebrew/lib"
      "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_standalone")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" -u -r "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_standalone")
    endif()
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/rl_tools/bin" TYPE EXECUTABLE FILES "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/src/rl/environments/pendulum/td3/cpu/rl_environments_pendulum_td3_training_blas")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas")
    execute_process(COMMAND /usr/bin/install_name_tool
      -delete_rpath "/opt/homebrew/lib"
      "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" -u -r "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas")
    endif()
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/rl_tools/bin" TYPE EXECUTABLE FILES "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/src/rl/environments/pendulum/td3/cpu/rl_environments_pendulum_td3_training_blas_benchmark")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas_benchmark" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas_benchmark")
    execute_process(COMMAND /usr/bin/install_name_tool
      -delete_rpath "/opt/homebrew/lib"
      "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas_benchmark")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" -u -r "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas_benchmark")
    endif()
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/rl_tools/bin" TYPE EXECUTABLE FILES "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/src/rl/environments/pendulum/td3/cpu/rl_environments_pendulum_td3_training_blas_tensorboard")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas_tensorboard" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas_tensorboard")
    execute_process(COMMAND /usr/bin/install_name_tool
      -delete_rpath "/opt/homebrew/lib"
      "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas_tensorboard")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip" -u -r "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/rl_tools/bin/rl_environments_pendulum_td3_training_blas_tensorboard")
    endif()
  endif()
endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
if(CMAKE_INSTALL_LOCAL_ONLY)
  file(WRITE "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/src/rl/environments/pendulum/td3/cpu/install_local_manifest.txt"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
endif()
