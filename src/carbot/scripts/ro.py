#!/usr/bin/env python3

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
from ultralytics import YOLO
import numpy as np
import time
import datetime
import os
import torch
import threading

class MultiAreaProcessor:
    def __init__(self):
        # 初始化ROS节点
        rospy.init_node('multi_area_processor', anonymous=True)
        
        # 加载YOLO模型
        try:
            default_model = '/home/remmus/smart_community/src/carbot/train/community_best_fresh.pt'
            if not os.path.isfile(default_model):
                default_model = '/home/remmus/smart_community/src/carbot/train/community_best.pt'
            if not os.path.isfile(default_model):
                default_model = '/home/remmus/smart_community/src/carbot/train/ro.pt'
            model_path = os.environ.get('CARBOT_PERSON_MODEL', default_model)
            self.model = YOLO(model_path)
            self.device = self._select_device()
            rospy.loginfo("YOLO model loaded successfully: %s (device=%s)", model_path, self.device)
        except Exception as e:
            rospy.logerr(f"Failed to load model: {e}")
            raise
        
        # Read class names from the weights so old ro.pt and the new best.pt
        # keep their own class order.
        self.class_names = {int(k): str(v) for k, v in self.model.names.items()}
        if set(self.class_names.values()) not in (
                {'community', 'uncommunity'},
                {'community_member', 'non_community_member'}):
            raise ValueError(f"人物模型类别不匹配: {model_path}: {self.class_names}")
        self.community_ids = {
            k for k, v in self.class_names.items()
            if v.lower() in ('community', 'community_member')
        }
        # 训练集中的部分人物（例如厨师立牌）在真实光照下置信度约为0.35，
        # 0.5 会把它过滤掉；通过NMS后使用0.30保留这些有效目标。
        # 低阈值让暗处/中间人物先进入候选集；最终计数仍由业务阈值控制。
        self.conf_threshold = float(os.environ.get('CARBOT_PERSON_CONF', '0.2'))
        self.inference_conf = float(os.environ.get('CARBOT_PERSON_INFERENCE_CONF', '0.15'))
        self.person_imgsz = int(os.environ.get('CARBOT_PERSON_IMGSZ', '960'))
        self.dark_mean_threshold = float(os.environ.get('CARBOT_PERSON_DARK_MEAN', '45'))
        self.dark_gamma = float(os.environ.get('CARBOT_PERSON_DARK_GAMMA', '1.5'))
        rospy.loginfo("人物检测置信度阈值: %.2f", self.conf_threshold)
        
        # 图像转换工具
        self.bridge = CvBridge()
        
        # 创建图像发布者（发布处理后的图像）
        self.image_pub_1 = rospy.Publisher("/ro1_detection_result", Image, queue_size=1)
        self.image_pub_2 = rospy.Publisher("/ro2_detection_result", Image, queue_size=1)
        
        # 两个话题共用一个模型，先初始化状态再订阅，并串行推理。
        self.a_processed = False
        self.b_processed = False
        self.processing_lock = threading.Lock()

        # 订阅/A_Community和/B_Community话题
        self.image_sub_1 = rospy.Subscriber("/ro1", Image, self.image_callback_ro1)
        self.image_sub_2 = rospy.Subscriber("/ro2", Image, self.image_callback_ro2)
        
    def image_callback_ro1(self, msg):
        with self.processing_lock:
            if not self.a_processed:
                self.a_processed = self.process_image(msg, "ro1", self.image_pub_1)
                self.check_all_processed()

    def image_callback_ro2(self, msg):
        with self.processing_lock:
            if not self.b_processed:
                self.b_processed = self.process_image(msg, "ro2", self.image_pub_2)
                self.check_all_processed()

    @staticmethod
    def _select_device():
        """Conservatively use CUDA only when its GPU architecture is included."""
        requested = os.environ.get('CARBOT_YOLO_DEVICE', 'auto').strip().lower()
        if requested == 'cpu':
            return 'cpu'
        if requested in ('auto', '0', 'cuda', 'cuda:0', 'gpu') and torch.cuda.is_available():
            try:
                major, minor = torch.cuda.get_device_capability(0)
                architecture = f'sm_{major}{minor}'
                supported = torch.cuda.get_arch_list()
                if architecture in supported:
                    return '0'
                rospy.logwarn('PyTorch不支持显卡架构%s（支持%s），人物识别使用CPU', architecture, supported)
            except Exception as exc:
                rospy.logwarn('无法检查CUDA兼容性，人物识别使用CPU: %s', exc)
        return 'cpu'

    def check_all_processed(self):
        """检查是否所有区域都已处理完毕"""
        if self.a_processed and self.b_processed:
            rospy.loginfo("All areas have been processed. Node will shutdown in 3 seconds.")
            rospy.sleep(3)
            rospy.signal_shutdown("All areas processed")

    def process_image(self, msg, area, publisher):
        """处理单张图片"""
        try:
            # 转换ROS图像消息为OpenCV格式
            try:
                cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            except CvBridgeError as e:
                rospy.logerr(f"CVBridge error for area {area}: {e}")
                return False
            
            # 检查图像是否有效
            if cv_image is None or cv_image.size == 0:
                rospy.logwarn(f"Received empty image for area {area}!")
                return False
            
            rospy.loginfo(f"Processing image for area {area}: {cv_image.shape}")
            
            # ro1 相机画面可能因朝向/阴影明显偏暗。先做自适应 gamma 提亮，
            # 再用稍大的输入尺寸，避免暗部人物完全没有候选框。
            gray_mean = float(cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY).mean())
            inference_image = cv_image
            inference_conf = self.conf_threshold
            inference_imgsz = self.person_imgsz
            if gray_mean < self.dark_mean_threshold:
                gamma = max(self.dark_gamma, 1.0)
                lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                                for i in range(256)], dtype=np.uint8)
                inference_image = cv2.LUT(cv_image, lut)
                inference_conf = min(inference_conf, self.inference_conf)
                inference_imgsz = 960
                rospy.loginfo("%s 画面偏暗(mean=%.1f)，启用gamma=%.2f、imgsz=%d、conf=%.2f",
                              area, gray_mean, gamma, inference_imgsz, inference_conf)
            else:
                rospy.loginfo("%s 画面亮度mean=%.1f，使用标准推理参数", area, gray_mean)

            # 使用YOLOv8进行推理
            results = self.model.predict(
                inference_image,
                device=self.device,
                imgsz=inference_imgsz,
                conf=min(inference_conf, self.inference_conf),
                iou=0.5,
                agnostic_nms=True,
                max_det=30,
                verbose=False,
            )
            
            # 记录原始检测数量和最高置信度，便于区分“没有框”和“阈值过滤”。
            raw_count = sum(len(result.boxes) for result in results if result.boxes is not None)
            raw_max_conf = max(
                (float(box.conf[0]) for result in results if result.boxes is not None for box in result.boxes),
                default=0.0,
            )
            rospy.loginfo("%s 原始检测框: %d，最高置信度: %.3f", area, raw_count, raw_max_conf)

            # 初始化计数器
            community_count = 0
            uncommunity_count = 0
            
            # 创建处理后的图像副本
            processed_image = inference_image.copy()
            
            # 解析检测结果
            if results:
                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        for box in boxes:
                            # 获取类别ID
                            cls_id = int(box.cls[0])
                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            rospy.loginfo("%s 候选框: class=%s conf=%.3f xyxy=(%d,%d,%d,%d)",
                                          area, self.class_names.get(cls_id, str(cls_id)),
                                          conf, x1, y1, x2, y2)
                            
                            # 只处理高置信度的检测
                            if conf < self.conf_threshold:
                                continue
                            
                            # 统计人数 according to the names embedded in the weights.
                            if cls_id in self.community_ids:
                                community_count += 1
                            else:
                                uncommunity_count += 1
                            
                            # 绘制检测框和标签
                            label = f"{self.class_names.get(cls_id, str(cls_id))} {conf:.2f}"
                            color = (0, 255, 0) if cls_id in self.community_ids else (0, 0, 255)
                            
                            cv2.rectangle(processed_image, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(processed_image, label, (x1, y1 - 10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # 计算总人数
            total_count = community_count + uncommunity_count
            
            # 在图像上显示统计信息
            stats_text = f"{area} Community: {community_count} | UnCommunity: {uncommunity_count} | Total: {total_count}"
            cv2.putText(processed_image, stats_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            # 在终端输出统计结果
            rospy.loginfo("*" * 50)
            rospy.loginfo(f"{area}街区检测结果:")
            rospy.loginfo(f"社区人员: {community_count}")
            rospy.loginfo(f"非社区人员: {uncommunity_count}")
            rospy.loginfo(f"总计: {total_count}")
            rospy.loginfo("*" * 50)
            
            # 将处理后的图像转换为ROS消息并发布
            try:
                # 输入已是uint8 BGR；避开OpenCV 5与Noetic的类型编号差异。
                processed_msg = self.bridge.cv2_to_imgmsg(processed_image)
                processed_msg.encoding = "bgr8"
                processed_msg.header.stamp = rospy.Time.now()
                publisher.publish(processed_msg)
                rospy.loginfo(f"Area {area} processed image published")
            except CvBridgeError as e:
                rospy.logerr(f"Error converting processed image for area {area}: {e}")
                return False
            
            # 保存处理后的图片到文件
            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            output_path = f'/home/remmus/smart_community/src/carbot/photos/ro_{area}_{timestamp}.jpg'
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            if not cv2.imwrite(output_path, processed_image):
                raise IOError(f"无法保存人物识别结果: {output_path}")
            rospy.loginfo(f"Processed image for area {area} saved to: {output_path}")
            return True
            
        except Exception as e:
            rospy.logerr(f"Error processing image for area {area}: {e}")
            rospy.logwarn("Area %s failed; waiting for another image to retry", area)
            return False

if __name__ == '__main__':
    try:
        processor = MultiAreaProcessor()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        rospy.loginfo("Shutdown complete")
