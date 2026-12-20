#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <std_msgs/String.h>
#include <mutex>
#include <memory>
#include <locale.h>

class ImageRouterNode {
private:
    ros::NodeHandle nh_;
    std::mutex mutex_;
    sensor_msgs::ImageConstPtr current_frame_;
    
    ros::Subscriber state_sub_;
    ros::Subscriber image_sub_;
    ros::Publisher pub_A_;
    ros::Publisher pub_B_;
    ros::Publisher pub_C_;
    // 识别点消息到达时，机器人相机可能仍在输出到达前的缓存帧。
    // 记录待发布的目标，在下一张实时相机帧到达时再路由。
    std::string pending_state_;
    
public:
    ImageRouterNode() {
        // 初始化订阅器和发布器
        state_sub_ = nh_.subscribe("/upload_photos", 10, &ImageRouterNode::stateCallback, this);
        image_sub_ = nh_.subscribe("/camera/image_raw", 10, &ImageRouterNode::imageCallback, this);
        
        pub_A_ = nh_.advertise<sensor_msgs::Image>("/ro1", 10);
        pub_B_ = nh_.advertise<sensor_msgs::Image>("/ro2", 10);
        pub_C_ = nh_.advertise<sensor_msgs::Image>("/cp", 10);
        
        ROS_INFO("订阅状态话题: /upload_photos");
        ROS_INFO("订阅图像话题: /camera/image_raw");
        ROS_INFO("创建发布器: /ro1, /ro2, /cp");
        ROS_INFO("节点已启动，等待状态和图像输入...");
    }
    
    void stateCallback(const std_msgs::String::ConstPtr& msg) {
        std::string state = msg->data;
        ROS_INFO("收到状态消息: %s", state.c_str());
        
        std::lock_guard<std::mutex> lock(mutex_);
        if (!current_frame_) {
            ROS_WARN("当前无可用图像帧");
            return;
        }
        
        // 不直接发布 current_frame_：它可能是机器人到达识别点前的旧帧。
        // imageCallback 会在下一张相机帧到达时完成路由。
        if (state == "识别点1") {
            pending_state_ = state;
            ROS_INFO("收到识别点1，等待下一张实时相机帧后发布到 /ro1");
        } else if (state == "识别点2") {
            pending_state_ = state;
            ROS_INFO("收到识别点2，等待下一张实时相机帧后发布到 /ro2");
        } else if (state == "识别点3") {
            pending_state_ = state;
            ROS_INFO("收到识别点3，等待下一张实时相机帧后发布到 /cp");
        } else {
            ROS_WARN("未知状态: %s", state.c_str());
        }
    }
    
    void imageCallback(const sensor_msgs::ImageConstPtr& msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        current_frame_ = msg;
        ROS_DEBUG("更新当前图像帧");

        if (pending_state_.empty()) {
            return;
        }

        if (pending_state_ == "识别点1") {
            ROS_INFO("发布最新相机帧到 /ro1");
            pub_A_.publish(msg);
        } else if (pending_state_ == "识别点2") {
            ROS_INFO("发布最新相机帧到 /ro2");
            pub_B_.publish(msg);
        } else if (pending_state_ == "识别点3") {
            ROS_INFO("发布最新相机帧到 /cp");
            pub_C_.publish(msg);
        }
        pending_state_.clear();
    }
};

int main(int argc, char** argv) {
    setlocale(LC_ALL, "");
    ros::init(argc, argv, "image_router_node");
    
    ImageRouterNode node;
    ros::spin();
    
    return 0;
}
