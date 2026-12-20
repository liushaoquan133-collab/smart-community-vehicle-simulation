# 智慧社区智能车辆仿真

基于 ROS Noetic 和 Gazebo 的智慧社区车辆仿真工作空间，包含车辆模型、传感器、导航配置、交通灯仿真及视觉识别脚本。

## 目录

- `src/carbot` 车辆功能包、启动文件、世界场景、地图和模型权重
- `src/gazebo_traffic_light` Gazebo 交通灯功能包
- `src/arbotix_ros-noetic-devel` ArbotiX ROS 功能包

## 构建

建议使用 Ubuntu 20.04、ROS Noetic 和 Gazebo 11。安装所需 ROS 依赖后，在项目根目录执行

```bash
source /opt/ros/noetic/setup.bash
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
source devel/setup.bash
```

## 仿真

启动文件位于 `src/carbot/launch`，例如

```bash
roslaunch carbot spawn_robot.launch
```

原项目部分启动文件和识别脚本可能包含原机器的绝对路径。运行前请根据本机环境调整路径，并安装识别脚本使用的 Python 依赖。导航与定位配置需结合实际地图检查。

本仓库整理自原 WSL 工作空间，未包含编译目录和调试照片。上传时未重新验证仿真运行。
