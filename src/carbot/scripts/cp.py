#!/usr/bin/env python3
import sys
sys.path.insert(0, "/home/remmus/.local/lib/python3.8/site-packages")

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image as ROSImage
from cv_bridge import CvBridge
from ultralytics import YOLO
from paddleocr import PaddleOCR
import os
import torch
import threading
from PIL import Image as PILImage, ImageFont, ImageDraw

class LicensePlateRecognizer:
    def __init__(self):
        # 初始化ROS节点
        rospy.init_node('license_plate_recognizer')
        
        # 加载YOLOv8模型
        self.model_path = os.environ.get(
            "CARBOT_PLATE_MODEL", "/home/remmus/smart_community/src/carbot/train/cp.pt")
        self.model = YOLO(self.model_path)
        if set(self.model.names.values()) != {'carnum'}:
            raise ValueError(f"车牌模型类别不匹配，应为carnum: {self.model_path}: {self.model.names}")
        self.device = self._select_device()
        rospy.loginfo("车牌权重: %s (device=%s)", self.model_path, self.device)
        rospy.loginfo(f"车牌模型加载成功! 类别数: {len(self.model.names)}")
        rospy.loginfo(f"模型类别名称: {self.model.names}")
        
        # 初始化PaddleOCR（优化车牌识别参数）
        self.ocr = PaddleOCR(
            use_angle_cls=True, 
            lang='ch', 
            use_gpu=False,
            rec_image_shape='3, 48, 320',
            rec_batch_num=1,
            det_db_box_thresh=0.45,
            det_db_unclip_ratio=1.8,
            show_log=False
        )
        rospy.loginfo("PaddleOCR初始化完成")
        
        # 初始化CV桥
        self.bridge = CvBridge()
        self.processed = False  # 车牌只识别一次，防止“识别点3”重复触发导致反复识别
        self.processing_lock = threading.Lock()
        
        # 加载中文字体
        self.font_path = self.find_chinese_font()
        if self.font_path:
            rospy.loginfo(f"找到中文字体: {self.font_path}")
        else:
            rospy.logwarn("未找到中文字体，将使用默认字体")
        
        # 发布结果图像话题
        self.result_pub = rospy.Publisher(
            '/license_plate_result_image',
            ROSImage,
            queue_size=1
        )
        
        # 结果保存目录
        self.output_dir = "/home/remmus/smart_community/src/carbot/photos/cp"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 检查写入权限
        self.check_write_permission()
        
        # 测试OCR功能
        self.test_ocr_on_sample()

        # 等模型、输出目录和发布者就绪后再接收图像。
        self.image_sub = rospy.Subscriber(
            '/cp', ROSImage, self.image_callback, queue_size=1)
        
        rospy.loginfo("车牌识别系统已启动，等待/cp话题的图像...")
        rospy.loginfo(f"结果图像将发布到: /license_plate_result_image")
        rospy.loginfo(f"结果将保存到: {self.output_dir}")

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
                rospy.logwarn('PyTorch不支持显卡架构%s（支持%s），车牌识别使用CPU', architecture, supported)
            except Exception as exc:
                rospy.logwarn('无法检查CUDA兼容性，车牌识别使用CPU: %s', exc)
        return 'cpu'

    def check_write_permission(self):
        """检查输出目录的写入权限"""
        try:
            test_file = os.path.join(self.output_dir, "test_write.jpg")
            cv2.imwrite(test_file, np.zeros((10,10,3), dtype=np.uint8))
            os.remove(test_file)
            rospy.loginfo(f"输出目录 {self.output_dir} 可写")
        except Exception as e:
            rospy.logerr(f"无法写入输出目录 {self.output_dir}: {str(e)}")
            self.output_dir = "/home/remmus/smart_community/src/carbot/photos"  # 回退
            os.makedirs(self.output_dir, exist_ok=True)
            rospy.loginfo(f"已切换到目录: {self.output_dir}")

    def test_ocr_on_sample(self):
        """测试OCR在样本图像上的表现（适配新解析函数）"""
        try:
            # 创建一个简单的测试图像
            test_img = np.ones((100, 300, 3), dtype=np.uint8) * 255
            cv2.putText(test_img, "测试ABC123", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
            test_rgb = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
            
            rospy.loginfo("开始OCR测试...")
            result = self.ocr.ocr(test_rgb, cls=True)
            test_text, test_conf = self.parse_ocr_result(result)
            rospy.loginfo(f"测试识别结果: {test_text}, 平均置信度:{test_conf:.2f}")
            
            # 保存测试图像
            test_path = os.path.join(self.output_dir, "ocr_test_image.jpg")
            cv2.imwrite(test_path, test_img)
            rospy.loginfo(f"OCR测试图像已保存至: {test_path}")
            
        except Exception as e:
            rospy.logerr(f"OCR测试失败: {str(e)}")
            import traceback
            rospy.logerr(traceback.format_exc())

    def find_chinese_font(self):
        """查找系统中可用的中文字体"""
        font_paths = [
            '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
            '/usr/share/fonts/truetype/arphic/ukai.ttc',
            '/usr/share/fonts/truetype/arphic/uming.ttc',
            '/mnt/c/Windows/Fonts/simhei.ttf',
            '/mnt/c/Windows/Fonts/simsun.ttc',
            '/mnt/c/Windows/Fonts/msyh.ttc',
            '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        ]
        
        for path in font_paths:
            if os.path.exists(path):
                return path
        
        # 尝试系统字体查找命令
        try:
            import subprocess
            result = subprocess.run(['fc-list', ':lang=zh'], capture_output=True, text=True)
            if result.returncode == 0 and result.stdout:
                for line in result.stdout.split('\n'):
                    if ':' in line:
                        font_path = line.split(':')[0]
                        if os.path.exists(font_path):
                            return font_path
        except:
            pass
        
        return None

    def put_chinese_text(self, image, text, position, font_size=30, color=(0, 255, 0)):
        """在图像上绘制中文字符"""
        try:
            image_pil = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(image_pil)
            
            if self.font_path and os.path.exists(self.font_path):
                font = ImageFont.truetype(self.font_path, font_size)
            else:
                font = ImageFont.load_default()
                rospy.logwarn("使用默认字体，中文字符可能显示异常")
            
            draw.text(position, text, font=font, fill=color)
            return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        except Exception as e:
            rospy.logwarn(f"使用PIL绘制文本失败: {str(e)}，回退到OpenCV")
            cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            return image

    def preprocess_license_plate(self, license_plate, filename):
        """优化车牌预处理：扩边、放大、全部输出RGB三通道图适配PaddleOCR"""
        try:
            # 1. 车牌区域扩边，防止文字贴边识别失败
            h, w = license_plate.shape[:2]
            pad = 12
            plate_padded = cv2.copyMakeBorder(license_plate, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

            # 2. 灰度化 + 放大2倍提升小字识别
            gray_plate = cv2.cvtColor(plate_padded, cv2.COLOR_BGR2GRAY)
            gray_plate = cv2.resize(gray_plate, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

            processed_plates = []
            
            # 方法1: 自适应阈值二值
            binary_plate1 = cv2.adaptiveThreshold(
                gray_plate, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=11,
                C=2
            )
            rgb1 = cv2.cvtColor(binary_plate1, cv2.COLOR_GRAY2RGB)
            processed_plates.append(("adaptive_binary", rgb1))
            
            # 方法2: OTSU正向二值
            _, binary_plate2 = cv2.threshold(gray_plate, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            rgb2 = cv2.cvtColor(binary_plate2, cv2.COLOR_GRAY2RGB)
            processed_plates.append(("otsu_binary", rgb2))
            
            # 方法3: 纯灰度转RGB
            rgb_gray = cv2.cvtColor(gray_plate, cv2.COLOR_GRAY2RGB)
            processed_plates.append(("gray", rgb_gray))
            
            # 方法4: CLAHE对比度增强
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced_plate = clahe.apply(gray_plate)
            rgb_enh = cv2.cvtColor(enhanced_plate, cv2.COLOR_GRAY2RGB)
            processed_plates.append(("enhanced_gray", rgb_enh))
            
            # 方法5: OTSU反向二值（适配黄底黑字车牌）
            _, binary_plate3 = cv2.threshold(gray_plate, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            rgb_inv = cv2.cvtColor(binary_plate3, cv2.COLOR_GRAY2RGB)
            processed_plates.append(("otsu_binary_inv", rgb_inv))
            
            # 保存调试灰度图
            for method_name, plate_img in processed_plates:
                gray_save = cv2.cvtColor(plate_img, cv2.COLOR_RGB2GRAY)
                debug_path = os.path.join(self.output_dir, f"{filename}_plate_{method_name}.jpg")
                cv2.imwrite(debug_path, gray_save)
            
            return processed_plates
            
        except Exception as e:
            rospy.logwarn(f"车牌预处理失败: {str(e)}")
            gray_plate = cv2.cvtColor(license_plate, cv2.COLOR_BGR2GRAY)
            rgb_back = cv2.cvtColor(gray_plate, cv2.COLOR_GRAY2RGB)
            return [("fallback_gray", rgb_back)]

    def parse_ocr_result(self, ocr_result):
        """修复PaddleOCR嵌套结构解析，返回(拼接文本,平均置信度)"""
        texts = []
        confidences = []
        # PaddleOCR标准嵌套：[ [检测框1,检测框2...], ... ]
        for img_res in ocr_result:
            if img_res is None or len(img_res) == 0:
                continue
            for det_item in img_res:
                # det_item = [四点坐标, (文字, 置信度)]
                if not isinstance(det_item, list) or len(det_item) < 2:
                    continue
                text_tuple = det_item[1]
                if len(text_tuple) != 2:
                    continue
                text, conf = text_tuple
                try:
                    conf_val = float(conf)
                except:
                    continue
                if conf_val > 0.3:
                    texts.append(text)
                    confidences.append(conf_val)
                    rospy.loginfo(f"单条识别文字:{text},单条置信度:{conf_val:.2f}")
        
        rospy.loginfo(f"提取文字列表: {texts}, 置信度列表:{confidences}")
        if len(texts) == 0:
            return "", 0.0
        full_text = "".join(texts)
        avg_conf = sum(confidences) / len(confidences)
        return full_text, avg_conf

    def image_callback(self, msg):
        # 同时只处理一帧；异常后保留下一帧重试的机会。
        if not self.processing_lock.acquire(blocking=False):
            return
        try:
            if self.processed:
                rospy.loginfo_throttle(3, "[已识别] 车牌已识别过，忽略后续重复帧")
                return
            rospy.loginfo("开始处理车牌图像；处理成功后忽略重复帧")

            # 转换ROS图像为OpenCV格式
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            if cv_image is None or cv_image.size == 0:
                raise ValueError("收到空的车牌图像")
            
            # 生成唯一文件名
            timestamp = rospy.Time.now().to_sec()
            filename = f"plate_{timestamp}"
            
            # 保存原始图像
            original_path = os.path.join(self.output_dir, f"{filename}_original.jpg")
            cv2.imwrite(original_path, cv_image)
            rospy.loginfo(f"原始图像已保存: {original_path}")
            
            # 使用YOLO检测车牌
            results = self.model.predict(cv_image, device=self.device, verbose=False)
            
            # 提取检测结果：YOLO 可能在同一帧里把同一块车牌/背景误检成多个框，
            # 这里只取置信度最高的一个框做 OCR，避免刷屏输出一堆重复/垃圾结果
            plates_found = False
            result_image = cv_image.copy()

            valid_plates = []  # (confidence, x1, y1, x2, y2)
            for result in results:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for i, box in enumerate(boxes):
                    class_id = class_ids[i]
                    confidence = confidences[i]

                    # 只处理车牌类别，过滤低置信度
                    if self.model.names[class_id] != 'carnum' or confidence < 0.5:
                        continue

                    x1, y1, x2, y2 = map(int, box)

                    # 过滤过小车牌框
                    plate_w = x2 - x1
                    plate_h = y2 - y1
                    if plate_w < 60 or plate_h < 20:
                        continue

                    valid_plates.append((confidence, x1, y1, x2, y2))

            if valid_plates:
                plates_found = True
                # 只 OCR 置信度最高的那个车牌
                valid_plates.sort(key=lambda p: p[0], reverse=True)
                confidence, x1, y1, x2, y2 = valid_plates[0]

                # 提取车牌区域
                license_plate_region = cv_image[y1:y2, x1:x2]

                rospy.loginfo(f"检测到车牌区域: {x1}, {y1}, {x2}, {y2}, YOLO置信度: {confidence:.2f}")

                # 保存原始裁剪车牌
                original_plate_path = os.path.join(self.output_dir, f"{filename}_plate_original.jpg")
                cv2.imwrite(original_plate_path, license_plate_region)

                # 多方案预处理
                processed_plates = self.preprocess_license_plate(license_plate_region, filename)

                # 遍历所有预处理方案，选置信度最高的结果
                best_result = ""
                best_confidence = 0.0
                for method_name, processed_plate in processed_plates:
                    rospy.loginfo(f"使用预处理方法: {method_name}")
                    ocr_result = self.ocr.ocr(processed_plate, cls=True)
                    plate_text, plate_conf = self.parse_ocr_result(ocr_result)

                    # 更新最优结果
                    if plate_text != "" and plate_conf > best_confidence:
                        best_result = plate_text
                        best_confidence = plate_conf
                        # 保存最优预处理图
                        gray_save = cv2.cvtColor(processed_plate, cv2.COLOR_RGB2GRAY)
                        best_debug_path = os.path.join(self.output_dir, f"{filename}_plate_best_{method_name}.jpg")
                        cv2.imwrite(best_debug_path, gray_save)

                # 最终识别文本
                if best_result == "":
                    plate_text = "未识别(所有方法失败)"
                else:
                    plate_text = best_result
                rospy.loginfo(f"最终车牌识别结果: {plate_text} | 最优OCR置信度: {best_confidence:.2f}")

                # 绘制边界框
                cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # YOLO置信度文字
                confidence_text = f"YOLO: {confidence:.2f}"
                cv2.putText(result_image, confidence_text, (x1, max(y1 - 10, 10)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # 车牌识别中文结果
                text_position = (x1, max(y1 - 35, 10))
                result_image = self.put_chinese_text(result_image, plate_text, text_position, font_size=20)
            
            if not plates_found:
                rospy.loginfo("未检测到车牌")
                result_image = cv_image.copy()
                result_image = self.put_chinese_text(result_image, "未检测到车牌", (50, 50), font_size=30, color=(0, 0, 255))
            
            # 保存并发布结果图
            result_path = os.path.join(self.output_dir, f"{filename}_result.jpg")
            if not cv2.imwrite(result_path, result_image):
                raise IOError(f"无法保存车牌识别结果: {result_path}")
            rospy.loginfo(f"结果图像已保存至: {result_path}")
            
            # 输入已是uint8 BGR；避开OpenCV 5与Noetic的类型编号差异。
            result_msg = self.bridge.cv2_to_imgmsg(result_image)
            result_msg.encoding = "bgr8"
            self.result_pub.publish(result_msg)
            rospy.loginfo("结果图像已发布到 /license_plate_result_image")
            self.processed = True
                
        except Exception as e:
            rospy.logerr(f"处理图像时出错: {str(e)}")
            import traceback
            rospy.logerr(traceback.format_exc())
            rospy.logwarn("本次车牌处理失败，等待下一张图像重试")
        finally:
            self.processing_lock.release()

if __name__ == '__main__':
    try:
        recognizer = LicensePlateRecognizer()
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.loginfo("车牌识别节点已关闭")
    except Exception as e:
        rospy.logerr(f"车牌识别节点启动失败: {str(e)}")
        import traceback
        rospy.logerr(traceback.format_exc())
