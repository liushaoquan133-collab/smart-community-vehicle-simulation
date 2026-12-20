#include <ros/ros.h>
#include <std_msgs/String.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Point.h>
#include <geometry_msgs/Quaternion.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <vector>
#include <string>
#include <set>
#include <locale.h>

struct NavPoint {
    double x, y, yaw;
};

class MainPublisher {
private:
    ros::NodeHandle nh_;
    std::vector<std::string> image_states_;
    std::vector<NavPoint> nav_points_;
    std::set<std::string> triggered_states_;   // 已触发过采集的识别点，防止重复触发
    
    ros::Publisher image_state_pub_;
    ros::Publisher waypoints_pub_;
    ros::Subscriber nav_state_sub_;
    
public:
    MainPublisher() {
        // 初始化状态列表
        image_states_ = {"识别点1", "识别点2", "识别点3"};
        
        // 初始化导航点
        nav_points_ = {
            {3.654, -0.098, 0.000},
            {3.654, -0.098, M_PI/4},
            {3.654, -0.098, M_PI/2},
            {3.654, 1.309, M_PI/2},
            {3.654, 1.309, M_PI*3/4},
            {2.750, 1.309, M_PI},
            {2.750, 1.309, M_PI*3/2},   // ro1
            {2.750, 1.309, M_PI/2},     // ro2
            {2.750, 1.309, M_PI},
            {1.710, 1.309, M_PI},
            {1.710, 1.309, M_PI*3/4},
            {1.710, 1.309, M_PI/2},
            {1.710, 3.700, M_PI/2},
            {1.710, 3.700, M_PI*3/4},
            {1.710, 3.700, M_PI},
            {0.560, 3.700, M_PI},
            {0.560, 3.700, M_PI*5/4},
            {0.560, 3.700, M_PI*3/2},
            {0.560, 2.752, M_PI*3/2},
            {0.560, 2.712, M_PI},       // cp
            {0.560, 2.712, M_PI*3/2},
            {0.560, -0.061, M_PI*3/2},
            {0.560, -0.061, M_PI},
            {-0.088, -0.088, 0.000}
        };
        
        image_state_pub_ = nh_.advertise<std_msgs::String>("/upload_photos", 10);
        waypoints_pub_ = nh_.advertise<geometry_msgs::PoseStamped>("/nav_points", 10);
        nav_state_sub_ = nh_.subscribe("/nav_status", 10, &MainPublisher::navStateCallback, this);
        
        ROS_INFO("创建发布器: /upload_photos");
        ROS_INFO("创建发布器: /nav_points");
        ROS_INFO("订阅话题: /nav_status");
        ROS_INFO("节点已启动，等待消息...");
        
        ROS_INFO("准备发布导航点...");
        ROS_INFO("准备发布 %zu 个导航点", nav_points_.size());
        publishWaypoints();
    }
    
    geometry_msgs::PoseStamped createPose(double x, double y, double z, double yaw) {
        geometry_msgs::PoseStamped pose;
        pose.header.stamp = ros::Time::now();
        pose.header.frame_id = "map";
        pose.pose.position.x = x;
        pose.pose.position.y = y;
        pose.pose.position.z = z;
        
        tf2::Quaternion q;
        q.setRPY(0, 0, yaw);
        pose.pose.orientation = tf2::toMsg(q);
        
        return pose;
    }
    
    void publishWaypoints() {
        ROS_INFO("等待订阅者连接...");
        ros::Duration(2).sleep();
        
        for (size_t i = 0; i < nav_points_.size(); ++i) {
            if (!ros::ok()) break;
            
            auto& wp = nav_points_[i];
            auto pose = createPose(wp.x, wp.y, 0.0, wp.yaw);
            waypoints_pub_.publish(pose);
            
            ros::Duration(0.2).sleep();
            ROS_INFO("已发布导航点 %zu: x=%.3f, y=%.3f, yaw=%.2f", 
                    i+1, wp.x, wp.y, wp.yaw);
        }
        ROS_INFO("所有导航点已发布完成");
    }
    
    void navStateCallback(const std_msgs::String::ConstPtr& msg) {
        std::string state = msg->data;

        // 把“导航点N已到达”映射到对应识别点
        std::string image_state;
        if (state == "导航点7已到达") {
            image_state = image_states_[0];
        } else if (state == "导航点8已到达") {
            image_state = image_states_[1];
        } else if (state == "导航点20已到达") {
            image_state = image_states_[2];
        } else {
            ROS_INFO("经过途径点");
            return;
        }

        // 每个识别点只触发一次采集，避免 move_base 在同一航点反复上报“已到达”导致重复识别
        if (triggered_states_.count(image_state)) {
            ROS_INFO("%s 已采集过，忽略重复触发", image_state.c_str());
            return;
        }
        triggered_states_.insert(image_state);

        std_msgs::String state_msg;
        state_msg.data = image_state;
        image_state_pub_.publish(state_msg);
        ROS_INFO("%s,开始采集图像数据", image_state.c_str());
    }
};

int main(int argc, char** argv) {
    setlocale(LC_ALL, "");
    ros::init(argc, argv, "main_node");
    
    MainPublisher publisher;
    ros::spin();
    
    return 0;
}