// Gazebo (Ignition Fortress) system plugin: colours the robot's headlight
// lamps and their spot lights from the payload-estimation progress.
//
// Attach it to the robot model (see model.urdf.xacro). It listens to the
// JSON status that scripts/payload_indicator.py publishes on /payload/status
// (bridged to Gazebo):
//   {"light": [r, g, b], "blink": true, ...}
// and applies that colour to
//   * every visual whose name contains <visual_match> (the lamp bulbs, made
//     to glow through their emissive colour), and
//   * every light whose name contains <light_match> (spot lights in front of
//     the lamps, which throw the coloured light onto the floor).
// The headlight housings keep their own look. When "blink" is set, lamps and
// lights alternate between full and dimmed brightness.
//
// Changes go through the world's visual_config / light_config services. That
// is the path the GUI uses to update rendering at run time. Requests are
// asynchronous and are only sent when the colour changes. A light request
// carries the light's full SDF definition (cone, attenuation, direction) with
// only the colour replaced.
//
// SDF parameters (all optional):
//   <topic>/payload/status</topic>
//   <visual_match>headlight_lamp</visual_match>
//   <light_match>headlight_light</light_match>
//   <blink_period>0.5</blink_period>     [s] sim time, full on/off cycle
//   <dim_factor>0.15</dim_factor>        brightness of the "off" blink phase

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <sdf/Light.hh>

#include <ignition/common/Console.hh>
#include <ignition/gazebo/Conversions.hh>
#include <ignition/gazebo/EntityComponentManager.hh>
#include <ignition/gazebo/System.hh>
#include <ignition/gazebo/Util.hh>
#include <ignition/gazebo/components/Light.hh>
#include <ignition/gazebo/components/Name.hh>
#include <ignition/gazebo/components/ParentEntity.hh>
#include <ignition/gazebo/components/Visual.hh>
#include <ignition/math/Color.hh>
#include <ignition/msgs/boolean.pb.h>
#include <ignition/msgs/light.pb.h>
#include <ignition/msgs/stringmsg.pb.h>
#include <ignition/msgs/visual.pb.h>
#include <ignition/msgs/Utility.hh>
#include <ignition/plugin/Register.hh>
#include <ignition/transport/Node.hh>

namespace estimation_group_6_project
{
namespace gz = ignition::gazebo;

class HeadlightIndicator
  : public gz::System,
  public gz::ISystemConfigure,
  public gz::ISystemPreUpdate
{
public:
  void Configure(
    const gz::Entity & _entity,
    const std::shared_ptr<const sdf::Element> & _sdf,
    gz::EntityComponentManager & _ecm,
    gz::EventManager &) override
  {
    this->model = _entity;
    if (_sdf->HasElement("topic")) {
      this->topic = _sdf->Get<std::string>("topic");
    }
    if (_sdf->HasElement("visual_match")) {
      this->visualMatch = _sdf->Get<std::string>("visual_match");
    }
    if (_sdf->HasElement("light_match")) {
      this->lightMatch = _sdf->Get<std::string>("light_match");
    }
    if (_sdf->HasElement("blink_period")) {
      this->blinkPeriod = _sdf->Get<double>("blink_period");
    }
    if (_sdf->HasElement("dim_factor")) {
      this->dim = _sdf->Get<double>("dim_factor");
    }

    auto world = gz::worldEntity(_ecm);
    auto name = _ecm.Component<gz::components::Name>(world);
    const std::string w = name ? name->Data() : std::string("default");
    this->visualService = "/world/" + w + "/visual_config";
    this->lightService = "/world/" + w + "/light_config";

    this->node.Subscribe(this->topic, &HeadlightIndicator::OnStatus, this);
    ignmsg << "HeadlightIndicator: [" << this->topic << "] -> visuals ["
           << this->visualMatch << "], lights [" << this->lightMatch << "]\n";
  }

  void PreUpdate(const gz::UpdateInfo & _info, gz::EntityComponentManager & _ecm) override
  {
    if (!this->found) {
      this->FindEntities(_ecm);
      if (!this->found) {
        return;
      }
    }

    std::array<double, 3> rgb;
    bool blink;
    {
      std::lock_guard<std::mutex> lock(this->mutex);
      if (!this->haveStatus) {
        return;
      }
      rgb = this->rgb;
      blink = this->blink;
    }

    const double t = std::chrono::duration<double>(_info.simTime).count();
    double k = 1.0;
    if (blink && this->blinkPeriod > 0.0 &&
      std::fmod(t, this->blinkPeriod) >= 0.5 * this->blinkPeriod)
    {
      k = this->dim;
    }
    const std::array<double, 3> c{rgb[0] * k, rgb[1] * k, rgb[2] * k};

    if (this->sentOnce && std::abs(c[0] - this->sent[0]) < 1e-3 &&
      std::abs(c[1] - this->sent[1]) < 1e-3 && std::abs(c[2] - this->sent[2]) < 1e-3)
    {
      return;
    }
    this->sent = c;
    this->sentOnce = true;
    this->Apply(c);
  }

private:
  struct LampLight
  {
    gz::Entity entity;
    gz::Entity parent;
    std::string name;
    sdf::Light base;   // full definition from the model, colour replaced at run time
  };

  void FindEntities(gz::EntityComponentManager & _ecm)
  {
    std::vector<gz::Entity> vis;
    _ecm.Each<gz::components::Visual, gz::components::Name>(
      [&](const gz::Entity & _e, const gz::components::Visual *,
      const gz::components::Name * _name) -> bool
      {
        if (_name->Data().find(this->visualMatch) != std::string::npos &&
        gz::topLevelModel(_e, _ecm) == this->model)
        {
          vis.push_back(_e);
        }
        return true;
      });

    std::vector<LampLight> lts;
    if (!this->lightMatch.empty()) {
      _ecm.Each<gz::components::Light, gz::components::Name>(
        [&](const gz::Entity & _e, const gz::components::Light * _light,
        const gz::components::Name * _name) -> bool
        {
          if (_name->Data().find(this->lightMatch) != std::string::npos &&
          gz::topLevelModel(_e, _ecm) == this->model)
          {
            auto parent = _ecm.Component<gz::components::ParentEntity>(_e);
            lts.push_back({_e, parent ? parent->Data() : gz::kNullEntity,
                _name->Data(), _light->Data()});
          }
          return true;
        });
    }

    if (vis.empty() && lts.empty()) {
      return;
    }
    this->visuals = vis;
    this->lights = lts;
    this->found = true;
    ignmsg << "HeadlightIndicator: driving " << this->visuals.size()
           << " lamp visuals and " << this->lights.size() << " lights\n";
  }

  void Apply(const std::array<double, 3> & _c)
  {
    const ignition::math::Color col(_c[0], _c[1], _c[2], 1.0);
    const ignition::math::Color spec(0.3 * _c[0], 0.3 * _c[1], 0.3 * _c[2], 1.0);

    std::function<void(const ignition::msgs::Boolean &, const bool)> cb =
      [](const ignition::msgs::Boolean &, const bool) {};

    for (auto e : this->visuals) {
      ignition::msgs::Visual req;
      req.set_id(e);
      auto mat = req.mutable_material();
      ignition::msgs::Set(mat->mutable_ambient(), col);
      ignition::msgs::Set(mat->mutable_diffuse(), col);
      ignition::msgs::Set(mat->mutable_emissive(), col);  // makes the lamps glow
      this->node.Request(this->visualService, req, cb);
    }

    for (const auto & l : this->lights) {
      ignition::msgs::Light req = gz::convert<ignition::msgs::Light>(l.base);
      req.set_id(l.entity);
      req.set_name(l.name);
      req.set_parent_id(l.parent);
      ignition::msgs::Set(req.mutable_diffuse(), col);
      ignition::msgs::Set(req.mutable_specular(), spec);
      this->node.Request(this->lightService, req, cb);
    }
  }

  void OnStatus(const ignition::msgs::StringMsg & _msg)
  {
    auto j = nlohmann::json::parse(_msg.data(), nullptr, false);
    if (j.is_discarded() || !j.contains("light") || !j["light"].is_array() ||
      j["light"].size() != 3)
    {
      return;
    }
    try {
      std::array<double, 3> c;
      for (int i = 0; i < 3; ++i) {
        c[i] = std::clamp(j["light"][i].get<double>(), 0.0, 1.0);
      }
      const bool b = j.value("blink", false);
      std::lock_guard<std::mutex> lock(this->mutex);
      this->rgb = c;
      this->blink = b;
      this->haveStatus = true;
    } catch (const nlohmann::json::exception &) {
      // malformed status: keep the previous colour
    }
  }

  ignition::transport::Node node;
  gz::Entity model{gz::kNullEntity};
  bool found{false};
  std::vector<gz::Entity> visuals;
  std::vector<LampLight> lights;
  std::string topic{"/payload/status"};
  std::string visualMatch{"headlight_lamp"};
  std::string lightMatch{"headlight_light"};
  std::string visualService;
  std::string lightService;
  double blinkPeriod{0.5};
  double dim{0.15};

  std::mutex mutex;
  bool haveStatus{false};
  std::array<double, 3> rgb{1.0, 1.0, 1.0};
  bool blink{false};

  bool sentOnce{false};
  std::array<double, 3> sent{-1.0, -1.0, -1.0};
};
}  // namespace estimation_group_6_project

IGNITION_ADD_PLUGIN(
  estimation_group_6_project::HeadlightIndicator,
  ignition::gazebo::System,
  estimation_group_6_project::HeadlightIndicator::ISystemConfigure,
  estimation_group_6_project::HeadlightIndicator::ISystemPreUpdate)
