#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交通灯视觉识别节点：
- 订阅 /camera/image_raw，用 HSV 颜色分割识别红/黄/绿灯
- 用 tf2 获取小车在 map 下的位姿，计算到各红绿灯的距离
- 在车前方的路口范围内遇红灯停车，连续确认绿灯后恢复
"""

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import String, Bool
from cv_bridge import CvBridge
import tf2_ros
import math
import threading


class TrafficLightDetector:
    def __init__(self):
        rospy.init_node("traffic_light_detector")

        # Gazebo会用world/state中的保存位置覆盖model初始位置。
        # 第二个灯已被移动，必须使用state位置，不能用旧的(1.488, 4.881)。
        self.lights = rospy.get_param("~lights", [[2.48791, 0.006568], [1.93418, 3.30871]])
        self.stop_distance = rospy.get_param("~stop_distance", 1.0)   # 灯前停车距离(米)
        self.min_area = rospy.get_param("~min_area", 400)             # 颜色区域最小像素面积
        self.stop_colors = rospy.get_param("~stop_colors", ["red"])   # 需要停车的灯色
        self.green_confirm_time = rospy.get_param("~green_confirm_time", 0.3)
        self.image_timeout = rospy.get_param("~image_timeout", 1.0)
        self.front_half_angle = math.radians(rospy.get_param("~front_half_angle", 60.0))

        self.bridge = CvBridge()
        self.current_color = "none"
        self.last_image_time = None
        self.green_since = None
        self.green_frames = 0
        self.stopped_light = None
        self.last_stop = None
        self.state_lock = threading.Lock()

        # tf2：获取小车位姿
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.detected_pub = rospy.Publisher("/traffic_light/detected", String, queue_size=1)
        self.stop_pub = rospy.Publisher("/traffic_light/stop", Bool, queue_size=1, latch=True)
        self.debug_pub = rospy.Publisher("/traffic_light/detection_image", Image, queue_size=1)

        rospy.Subscriber("/camera/image_raw", Image, self.image_callback,
                         queue_size=1, buff_size=8 * 1024 * 1024)

        # 定时器：距离判定 + 停车决策
        rospy.Timer(rospy.Duration(0.1), self.timer_callback)

        rospy.loginfo("交通灯检测节点已启动，等待图像...")
        rospy.loginfo("红绿灯停车坐标(map): %s; 停车距离: %.2fm; 绿灯确认: %.2fs",
                      self.lights, self.stop_distance, self.green_confirm_time)

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logerr("图像转换失败: %s", e)
            return

        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # 红色（H 色相绕回，分两段）
        red1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
        red2 = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
        red_mask = cv2.bitwise_or(red1, red2)
        green_mask = cv2.inRange(hsv, (40, 70, 50), (80, 255, 255))
        yellow_mask = cv2.inRange(hsv, (20, 70, 50), (35, 255, 255))

        areas = {
            "red": cv2.countNonZero(red_mask),
            "green": cv2.countNonZero(green_mask),
            "yellow": cv2.countNonZero(yellow_mask),
        }

        # 取面积最大的颜色，低于阈值视为无灯
        best_color, best_area = "none", 0
        for color, area in areas.items():
            if area > best_area:
                best_color, best_area = color, area

        if best_area < self.min_area:
            best_color = "none"

        now = rospy.Time.now().to_sec()
        with self.state_lock:
            if best_color != self.current_color:
                rospy.loginfo("检测到灯色: %s (面积=%d)", best_color, best_area)
            continuous = (self.last_image_time is not None and
                          0 <= now - self.last_image_time <= self.image_timeout)
            if best_color == "green":
                if self.current_color != "green" or not continuous:
                    self.green_since = now
                    self.green_frames = 0
                self.green_frames += 1
            else:
                self.green_since = None
                self.green_frames = 0
            self.current_color = best_color
            self.last_image_time = now
        self.detected_pub.publish(String(data=best_color))

        # 调试图像：三色掩膜叠加 + 当前灯色文字
        debug = cv_image.copy()
        overlay = np.zeros_like(cv_image)
        overlay[red_mask > 0] = (0, 0, 255)
        overlay[green_mask > 0] = (0, 255, 0)
        overlay[yellow_mask > 0] = (0, 255, 255)
        debug = cv2.addWeighted(debug, 0.5, overlay, 0.5, 0)
        cv2.putText(debug, best_color, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        try:
            debug_msg = self.bridge.cv2_to_imgmsg(debug)
            debug_msg.encoding = "bgr8"
            debug_msg.header = msg.header
            self.debug_pub.publish(debug_msg)
        except Exception as e:
            rospy.logwarn_throttle(5, "交通灯调试图像发布失败: %s" % e)

    def get_robot_pose(self):
        try:
            trans = self.tf_buffer.lookup_transform("map", "base_footprint", rospy.Time(0))
            q = trans.transform.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                             1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            return trans.transform.translation.x, trans.transform.translation.y, yaw
        except Exception as e:
            rospy.logwarn_throttle(5, "无法获取小车map位姿，暂时保持停车: %s" % e)
            return None

    def publish_stop(self, stop, reason):
        self.stop_pub.publish(Bool(data=stop))
        if stop != self.last_stop:
            if stop:
                rospy.logwarn("红绿灯控制: 停车; %s", reason)
            else:
                rospy.loginfo("红绿灯控制: 放行; %s", reason)
            self.last_stop = stop

    def timer_callback(self, event):
        pose = self.get_robot_pose()
        now = rospy.Time.now().to_sec()
        with self.state_lock:
            if pose is None:
                self.publish_stop(True, "位姿不可用，等待定位恢复")
                return
            x, y, yaw = pose
            ahead = []
            for index, (lx, ly) in enumerate(self.lights):
                dx, dy = lx - x, ly - y
                forward = dx * math.cos(yaw) + dy * math.sin(yaw)
                lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
                if forward > 0 and abs(math.atan2(lateral, forward)) <= self.front_half_angle:
                    ahead.append((math.hypot(dx, dy), index))
            distance, nearest = min(ahead) if ahead else (float("inf"), None)
            fresh = (self.last_image_time is not None and
                     0 <= now - self.last_image_time <= self.image_timeout)

            if self.stopped_light is not None:
                green_confirmed = (fresh and self.current_color == "green" and
                                   self.green_frames >= 2 and self.green_since is not None and
                                   self.last_image_time - self.green_since >= self.green_confirm_time and
                                   nearest == self.stopped_light)
                if green_confirmed:
                    light_number = self.stopped_light + 1
                    self.stopped_light = None
                    self.publish_stop(False, "路口%d连续确认绿灯，恢复当前航点" % light_number)
                else:
                    self.publish_stop(True, "路口%d等待绿灯，当前灯色=%s" %
                                      (self.stopped_light + 1, self.current_color))
                return

            if fresh and self.current_color in self.stop_colors and distance <= self.stop_distance:
                self.stopped_light = nearest
                self.publish_stop(True, "路口%d红灯，距离%.2fm，小车位置(%.3f, %.3f)" %
                                  (nearest + 1, distance, x, y))
            else:
                self.publish_stop(False, "车前方停车范围内未检测到红灯")


if __name__ == "__main__":
    try:
        node = TrafficLightDetector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
