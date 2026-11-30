# Install script for directory: /Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/external/rl_tools/external/highfive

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
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/share/HighFive/CMake" TYPE FILE FILES
    "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/external/rl_tools/external/highfive/CMake/HighFiveTargetDeps.cmake"
    "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/external/highfive/HighFiveConfig.cmake"
    "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/external/highfive/HighFiveConfigVersion.cmake"
    )
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/share/HighFive/CMake/HighFiveTargets.cmake")
    file(DIFFERENT _cmake_export_file_changed FILES
         "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/share/HighFive/CMake/HighFiveTargets.cmake"
         "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/external/highfive/CMakeFiles/Export/3b04e8d7dfee8082e1db69ea70817037/HighFiveTargets.cmake")
    if(_cmake_export_file_changed)
      file(GLOB _cmake_old_config_files "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/share/HighFive/CMake/HighFiveTargets-*.cmake")
      if(_cmake_old_config_files)
        string(REPLACE ";" ", " _cmake_old_config_files_text "${_cmake_old_config_files}")
        message(STATUS "Old export file \"$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/share/HighFive/CMake/HighFiveTargets.cmake\" will be replaced.  Removing files [${_cmake_old_config_files_text}].")
        unset(_cmake_old_config_files_text)
        file(REMOVE ${_cmake_old_config_files})
      endif()
      unset(_cmake_old_config_files)
    endif()
    unset(_cmake_export_file_changed)
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/share/HighFive/CMake" TYPE FILE FILES "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/external/highfive/CMakeFiles/Export/3b04e8d7dfee8082e1db69ea70817037/HighFiveTargets.cmake")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include" TYPE DIRECTORY FILES "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/external/rl_tools/external/highfive/include/" REGEX "/[^/]*\\.in$" EXCLUDE)
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include" TYPE DIRECTORY FILES "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/external/highfive/include/")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for each subdirectory.
  include("/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/external/highfive/src/examples/cmake_install.cmake")
  include("/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/external/highfive/doc/cmake_install.cmake")

endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
if(CMAKE_INSTALL_LOCAL_ONLY)
  file(WRITE "/Users/jay/Developer/brockUniversity/4F90/crazyflie/l2f/learning_to_fly/build_mission_E_2000001_crash200_bonus0_ss/external/rl_tools/external/highfive/install_local_manifest.txt"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
endif()
