#include <cmath>
#include <functional>
#include <string>

#include <gazebo/common/Console.hh>
#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/msgs/msgs.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/transport/transport.hh>
#include <ignition/math/Color.hh>

namespace gazebo
{
class TrafficLightCyclePlugin : public ModelPlugin
{
public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override
  {
    this->model = model;
    this->greenDuration = sdf->HasElement("green_duration") ? sdf->Get<double>("green_duration") : 15.0;
    this->yellowDuration = sdf->HasElement("yellow_duration") ? sdf->Get<double>("yellow_duration") : 3.0;
    this->redDuration = sdf->HasElement("red_duration") ? sdf->Get<double>("red_duration") : 10.0;
    this->cycleDuration = this->greenDuration + this->yellowDuration + this->redDuration;

    this->parentName = model->GetScopedName() + "::structure";
    this->redVisualName = this->parentName + "::red_lens";
    this->yellowVisualName = this->parentName + "::yellow_lens";
    this->greenVisualName = this->parentName + "::green_lens";

    this->node.reset(new transport::Node());
    this->node->Init(model->GetWorld()->Name());
    this->visualPub = this->node->Advertise<msgs::Visual>("~/visual");

    this->updateConnection = event::Events::ConnectWorldUpdateBegin(
      std::bind(&TrafficLightCyclePlugin::OnUpdate, this));

    gzmsg << "[traffic_light_cycle] Loaded for " << model->GetScopedName()
          << " green=" << this->greenDuration
          << "s yellow=" << this->yellowDuration
          << "s red=" << this->redDuration << "s\n";
  }

private:
  enum class State
  {
    Green,
    Yellow,
    Red,
    Unknown
  };

  void OnUpdate()
  {
    if (!this->model || this->cycleDuration <= 0.0)
    {
      return;
    }

    const double t = std::fmod(this->model->GetWorld()->SimTime().Double(), this->cycleDuration);
    State state = State::Red;
    if (t < this->greenDuration)
    {
      state = State::Green;
    }
    else if (t < this->greenDuration + this->yellowDuration)
    {
      state = State::Yellow;
    }

    if (state == this->lastState)
    {
      return;
    }

    this->lastState = state;
    gzmsg << "[traffic_light_cycle] State: " << this->StateName(state) << "\n";
    this->SetLens(this->redVisualName, ignition::math::Color(1.0, 0.02, 0.02, 1.0), state == State::Red);
    this->SetLens(this->yellowVisualName, ignition::math::Color(1.0, 0.78, 0.02, 1.0), state == State::Yellow);
    this->SetLens(this->greenVisualName, ignition::math::Color(0.02, 1.0, 0.08, 1.0), state == State::Green);
  }

  void SetLens(const std::string &visualName, const ignition::math::Color &color, bool active)
  {
    msgs::Visual msg;
    msg.set_name(visualName);
    msg.set_parent_name(this->parentName);

    const double diffuseScale = active ? 1.0 : 0.28;
    const double ambientScale = active ? 0.95 : 0.20;
    const double emissiveScale = active ? 2.6 : 0.0;
    msgs::Set(msg.mutable_material()->mutable_diffuse(),
      ignition::math::Color(color.R() * diffuseScale, color.G() * diffuseScale, color.B() * diffuseScale, 1.0));
    msgs::Set(msg.mutable_material()->mutable_ambient(),
      ignition::math::Color(color.R() * ambientScale, color.G() * ambientScale, color.B() * ambientScale, 1.0));
    msgs::Set(msg.mutable_material()->mutable_emissive(),
      ignition::math::Color(color.R() * emissiveScale, color.G() * emissiveScale, color.B() * emissiveScale, 1.0));

    this->visualPub->Publish(msg);
  }

  const char *StateName(State state) const
  {
    switch (state)
    {
      case State::Green:
        return "green";
      case State::Yellow:
        return "yellow";
      case State::Red:
        return "red";
      default:
        return "unknown";
    }
  }

  physics::ModelPtr model;
  transport::NodePtr node;
  transport::PublisherPtr visualPub;
  event::ConnectionPtr updateConnection;
  std::string parentName;
  std::string redVisualName;
  std::string yellowVisualName;
  std::string greenVisualName;
  double greenDuration = 15.0;
  double yellowDuration = 3.0;
  double redDuration = 10.0;
  double cycleDuration = 28.0;
  State lastState = State::Unknown;
};

GZ_REGISTER_MODEL_PLUGIN(TrafficLightCyclePlugin)
}  // namespace gazebo
