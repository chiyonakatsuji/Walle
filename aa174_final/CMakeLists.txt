cmake_minimum_required(VERSION 3.8)
project(aa174_final)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# pure-Python helpers (planning, control laws, frontier search, mission logic)
ament_python_install_package(${PROJECT_NAME})

# ROS2 nodes.
# Make sure the scripts are executable even if the files lost their "x" permission when
# copied (zip, download, shared drive); otherwise `ros2 run/launch` says "executable not found"
# when you build with --symlink-install.
set(NODE_SCRIPTS scripts/navigator.py scripts/explorer.py scripts/perception.py)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)
  foreach(s ${NODE_SCRIPTS})
    file(CHMOD ${CMAKE_CURRENT_SOURCE_DIR}/${s}
         PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endforeach()
endif()
install(PROGRAMS
  scripts/navigator.py
  scripts/explorer.py
  scripts/perception.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
