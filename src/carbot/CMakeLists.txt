cmake_minimum_required(VERSION 3.0.2)
project(carbot)

## Compile as C++11, supported in ROS Kinetic and newer
add_compile_options(-std=c++11)

## Find catkin macros and libraries
find_package(catkin REQUIRED COMPONENTS
  actionlib
  actionlib_msgs
  amcl
  cv_bridge
  gazebo_plugins
  gazebo_ros
  geometry_msgs
  gmapping
  image_transport
  joint_state_publisher_gui
  map_server
  message_generation
  move_base
  nav_msgs
  robot_state_publisher
  roscpp
  rospy
  sensor_msgs
  std_msgs
  tf
  tf2
  tf2_geometry_msgs
  tf2_ros
  urdf
  xacro
)

## Gazebo（供交通信号灯循环 ModelPlugin 使用）
find_package(gazebo REQUIRED)
link_directories(${GAZEBO_LIBRARY_DIRS})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${GAZEBO_CXX_FLAGS}")

###################################
## catkin specific configuration ##
###################################
catkin_package(
#  INCLUDE_DIRS include
#  LIBRARIES carbot
  CATKIN_DEPENDS 
    actionlib
    actionlib_msgs
    amcl
    cv_bridge
    gazebo_plugins
    gazebo_ros
    geometry_msgs
    gmapping
    image_transport
    joint_state_publisher_gui
    map_server
    message_runtime
    move_base
    nav_msgs
    robot_state_publisher
    roscpp
    rospy
    sensor_msgs
    std_msgs
    tf
    tf2
    tf2_geometry_msgs
    tf2_ros
    urdf
    xacro
)

###########
## Build ##
###########

## Specify additional locations of header files
include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${GAZEBO_INCLUDE_DIRS}
)

## 添加C++版本的可执行文件
add_executable(camera_catch_node src/camera_catch.cpp)
add_executable(main_node src/main.cpp)
add_executable(navigation_node src/navigation.cpp)

## 添加依赖
add_dependencies(camera_catch_node ${catkin_EXPORTED_TARGETS})
add_dependencies(main_node ${catkin_EXPORTED_TARGETS})
add_dependencies(navigation_node ${catkin_EXPORTED_TARGETS})

## 指定链接库
target_link_libraries(camera_catch_node ${catkin_LIBRARIES})
target_link_libraries(main_node ${catkin_LIBRARIES})
target_link_libraries(navigation_node ${catkin_LIBRARIES})

## 交通信号灯循环插件（纯 Gazebo ModelPlugin，被 worlds/ground.world 中的 traffic_light_gantry 模型引用）
add_library(traffic_light_cycle_plugin SHARED
  src/traffic_light_cycle_plugin.cpp
)
target_link_libraries(traffic_light_cycle_plugin
  ${GAZEBO_LIBRARIES}
)

#############
## Install ##
#############

## 安装C++可执行文件
install(TARGETS camera_catch_node main_node navigation_node
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## 安装交通信号灯插件库（供 Gazebo 插件路径查找）
install(TARGETS traffic_light_cycle_plugin
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
)

## 安装Python脚本
catkin_install_python(PROGRAMS
  scripts/cp.py
  scripts/ro.py
  scripts/traffic_light_detector.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## 安装launch文件
install(DIRECTORY launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)