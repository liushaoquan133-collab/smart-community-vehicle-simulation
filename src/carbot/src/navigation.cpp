#include <ros/ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <move_base_msgs/MoveBaseAction.h>
#include <actionlib/client/simple_action_client.h>
#include <std_msgs/String.h>
#include <std_msgs/Bool.h>
#include <deque>
#include <mutex>
#include <thread>
#include <locale.h>

typedef actionlib::SimpleActionClient<move_base_msgs::MoveBaseAction> MoveBaseClient;

class WaypointNavigator {
private:
    ros::NodeHandle nh_;
    std::deque<std::pair<int, geometry_msgs::PoseStamped>> waypoint_queue_;
    std::mutex queue_mutex_;
    int current_goal_id_;
    int waypoint_counter_;
    bool is_navigating_;
    
    ros::Subscriber waypoint_sub_;
    ros::Publisher status_pub_;
    ros::Subscriber light_stop_sub_;
    MoveBaseClient move_base_client_;

    std::thread navigation_thread_;

    bool light_stop_;
    
public:
    WaypointNavigator() : 
        move_base_client_("move_base", true),
        current_goal_id_(0),
        waypoint_counter_(1),
        is_navigating_(false),
        light_stop_(false) {
        
        waypoint_sub_ = nh_.subscribe("/nav_points", 10, &WaypointNavigator::waypointCallback, this);
        status_pub_ = nh_.advertise<std_msgs::String>("/nav_status", 10);
        light_stop_sub_ = nh_.subscribe("/traffic_light/stop", 10, &WaypointNavigator::lightStopCallback, this);
        
        ROS_INFO("等待move_base动作服务器...");
        move_base_client_.waitForServer();
        ROS_INFO("已连接move_base动作服务器!");
        
        navigation_thread_ = std::thread(&WaypointNavigator::processNavigation, this);
        
        ROS_INFO("导航节点已启动，等待航点...");
    }
    
    ~WaypointNavigator() {
        if (navigation_thread_.joinable()) {
            navigation_thread_.join();
        }
    }
    
    void waypointCallback(const geometry_msgs::PoseStamped::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        int waypoint_id = waypoint_counter_++;
        waypoint_queue_.push_back(std::make_pair(waypoint_id, *msg));
        ROS_INFO("已添加航点 %d 到队列", waypoint_id);
    }

    void lightStopCallback(const std_msgs::Bool::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        light_stop_ = msg->data;
        if (light_stop_ && is_navigating_) {
            ROS_WARN("前方红灯，取消当前导航目标，停车等待");
            move_base_client_.cancelGoal();
        }
    }

    void processNavigation() {
        ros::Rate rate(2); // 2Hz
        
        while (ros::ok()) {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            
            if (!is_navigating_ && !waypoint_queue_.empty() && !light_stop_) {
                auto& waypoint = waypoint_queue_.front();
                current_goal_id_ = waypoint.first;
                is_navigating_ = true;
                
                lock.unlock();
                
                move_base_msgs::MoveBaseGoal goal;
                goal.target_pose = waypoint.second;
                goal.target_pose.header.stamp = ros::Time::now();
                
                move_base_client_.sendGoal(goal, 
                    boost::bind(&WaypointNavigator::navigationDoneCB, this, _1, _2));
                
                ROS_INFO("开始导航至航点 %d", current_goal_id_);
            } else {
                lock.unlock();
            }
            
            rate.sleep();
        }
    }
    
    void navigationDoneCB(const actionlib::SimpleClientGoalState& state,
                         const move_base_msgs::MoveBaseResultConstPtr& result) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        
        if (state == actionlib::SimpleClientGoalState::SUCCEEDED) {
            if (!waypoint_queue_.empty()) {
                int completed_id = waypoint_queue_.front().first;
                waypoint_queue_.pop_front();
                
                std_msgs::String status_msg;
                status_msg.data = "导航点" + std::to_string(completed_id) + "已到达";
                status_pub_.publish(status_msg);
                ROS_INFO("%s", status_msg.data.c_str());
            }
        } else if (state == actionlib::SimpleClientGoalState::PREEMPTED) {
            ROS_INFO("导航目标被取消（红灯停车），航点 %d 待绿灯恢复", current_goal_id_);
        } else {
            ROS_WARN("导航至航点 %d 失败: %s", current_goal_id_, state.toString().c_str());
        }
        
        is_navigating_ = false;
        current_goal_id_ = 0;
    }
};

int main(int argc, char** argv) {
    setlocale(LC_ALL, "");
    ros::init(argc, argv, "nav_nodes");
    
    WaypointNavigator navigator;
    ros::spin();
    
    return 0;
}