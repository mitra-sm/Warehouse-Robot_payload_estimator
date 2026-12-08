cmake_minimum_required(VERSION 3.8)
project(estimation_group_6_project)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(ignition-gazebo6 REQUIRED)
find_package(ignition-msgs8 REQUIRED)
find_package(ignition-transport11 REQUIRED)
find_package(ignition-plugin1 REQUIRED)
find_package(ignition-gui6 REQUIRED)
find_package(ignition-rendering6 REQUIRED)
find_package(ignition-common4 REQUIRED)
find_package(Qt5 COMPONENTS Core Quick QuickControls2 REQUIRED)

# Gazebo GUI panel: payload mass estimate + zone (loaded by config/gui.config)
qt5_wrap_cpp(payload_panel_moc src/payload_panel/PayloadPanel.hh)
qt5_add_resources(payload_panel_rcc src/payload_panel/PayloadPanel.qrc)
add_library(PayloadPanel SHARED
  src/payload_panel/PayloadPanel.cc
  ${payload_panel_moc}
  ${payload_panel_rcc}
)
target_link_libraries(PayloadPanel
  ignition-gui6::ignition-gui6
  ignition-rendering6::ignition-rendering6
  ignition-common4::ignition-common4
  ignition-msgs8::ignition-msgs8
  ignition-transport11::ignition-transport11
  ignition-plugin1::register
  Qt5::Core
  Qt5::Quick
  Qt5::QuickControls2
)

# Gazebo system plugin: headlight colour from the estimation progress
# (attached to the robot in models/mobile_robot/model.urdf.xacro)
add_library(HeadlightIndicator SHARED
  src/headlight_indicator/HeadlightIndicator.cc
)
target_link_libraries(HeadlightIndicator
  ignition-gazebo6::core
  ignition-msgs8::ignition-msgs8
  ignition-transport11::ignition-transport11
  ignition-plugin1::register
  nlohmann_json::nlohmann_json
)

# Gazebo plugins (built + the course's prebuilt beacon plugin) -> lib/<package>,
# which the launch files add to the Gazebo plugin paths
install(TARGETS PayloadPanel HeadlightIndicator
  LIBRARY DESTINATION lib/${PROJECT_NAME}
)
install(FILES lib/libRangeBeaconPlugin.so
  DESTINATION lib/${PROJECT_NAME}
)

# Python nodes: the module, plus one executable per node for `ros2 run`
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS
  scripts/parameter_estimator
  scripts/ekf_node
  scripts/controller
  scripts/benchmark
  scripts/kinematics_id
  scripts/plot_results
  scripts/payload_indicator.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  config
  worlds
  models
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
