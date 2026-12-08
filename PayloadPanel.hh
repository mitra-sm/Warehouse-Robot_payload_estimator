// Gazebo (Ignition Fortress) GUI panel that shows the payload-mass estimate
// published by the estimation nodes, plus the sorting zone it implies.
//
// Input: an ignition.msgs.StringMsg topic (default /payload/status) carrying
// JSON written by scripts/payload_indicator.py, bridged from ROS 2:
//   {"phase": "navigate", "final": true, "mass": 6.12, "std": 0.13,
//    "rls": 6.05, "zone": "red", "threshold": 5.0, "estimator": "ols_imu",
//    "light": [0.95, 0.1, 0.1], "blink": false, "light_text": "final: RED zone"}
// "light" is the robot headlight colour (set by the HeadlightIndicator plugin).
//
// Camera "zoom on done": when the mission phase turns to "done" (robot parked),
// the panel smoothly moves the 3D view's camera to a close three-quarter front
// view of the robot, so the glowing lamps and the light pool are visible. It
// can be replayed with the panel's "View robot" button. Plugin config
// (gui.config, all optional):
//   <zoom_on_done>true</zoom_on_done>
//   <zoom_target>mobile_robot</zoom_target>   model (visual) to look at
//   <zoom_duration>3.0</zoom_duration>        [s] ease-in/out animation
//   <zoom_front>1.7</zoom_front>              [m] camera ahead of the robot
//   <zoom_side>1.4</zoom_side>                [m] sideways, toward the arena centre
//   <zoom_height>1.0</zoom_height>            [m] above the floor

#ifndef WAREHOUSE_SIMULATION_PAYLOAD_PANEL_HH_
#define WAREHOUSE_SIMULATION_PAYLOAD_PANEL_HH_

#include <chrono>
#include <mutex>
#include <string>

#include <ignition/gui/Plugin.hh>
#include <ignition/math/Pose3.hh>
#include <ignition/msgs/stringmsg.pb.h>
#include <ignition/rendering/Camera.hh>
#include <ignition/transport/Node.hh>

namespace estimation_group_6_project
{
class PayloadPanel : public ignition::gui::Plugin
{
  Q_OBJECT

  Q_PROPERTY(QString massText READ MassText NOTIFY Updated)
  Q_PROPERTY(QString detailText READ DetailText NOTIFY Updated)
  Q_PROPERTY(QString zoneText READ ZoneText NOTIFY Updated)
  Q_PROPERTY(QString zoneColor READ ZoneColor NOTIFY Updated)
  Q_PROPERTY(QString phaseText READ PhaseText NOTIFY Updated)
  Q_PROPERTY(QString lightColor READ LightColor NOTIFY Updated)
  Q_PROPERTY(QString lightText READ LightText NOTIFY Updated)
  Q_PROPERTY(bool lightBlink READ LightBlink NOTIFY Updated)
  Q_PROPERTY(QString warningText READ WarningText NOTIFY Updated)

public:
  PayloadPanel();
  ~PayloadPanel() override = default;

  void LoadConfig(const tinyxml2::XMLElement * _pluginElem) override;

  /// \brief Replay the camera zoom to the robot ("View robot" button).
  Q_INVOKABLE void ViewRobot();

  QString MassText() const {return this->massText;}
  QString DetailText() const {return this->detailText;}
  QString ZoneText() const {return this->zoneText;}
  QString ZoneColor() const {return this->zoneColor;}
  QString PhaseText() const {return this->phaseText;}
  QString LightColor() const {return this->lightColor;}
  QString LightText() const {return this->lightText;}
  bool LightBlink() const {return this->lightBlink;}
  QString WarningText() const {return this->warningText;}

signals:
  void Updated();

protected:
  /// \brief Receives the GUI render event (render thread) to drive the camera.
  bool eventFilter(QObject * _obj, QEvent * _event) override;

private slots:
  void OnStatus(const QString & _json);

private:
  void OnMsg(const ignition::msgs::StringMsg & _msg);
  void OnRender();
  bool ComputeZoomTarget(ignition::math::Pose3d & _target);

  ignition::transport::Node node;
  std::string topic{"/payload/status"};

  QString massText{"--.-- kg"};
  QString detailText{"waiting for the estimator..."};
  QString zoneText{"NOT DECIDED"};
  QString zoneColor{"#9e9e9e"};
  QString phaseText{"-"};
  QString lightColor{"#e6e6e6"};
  QString lightText{"waiting for mission"};
  bool lightBlink{false};
  QString warningText;

  // ---- camera zoom (requested from the GUI thread, run in the render thread)
  std::mutex zoomMutex;
  bool zoomRequested{false};
  bool zoomOnDone{true};
  std::string zoomTarget{"mobile_robot"};
  double zoomDuration{3.0};
  double zoomFront{1.7};
  double zoomSide{1.4};
  double zoomHeight{1.0};

  ignition::rendering::CameraPtr camera;
  bool animating{false};
  ignition::math::Pose3d startPose;
  ignition::math::Pose3d endPose;
  std::chrono::steady_clock::time_point animStart;
};
}  // namespace estimation_group_6_project

#endif  // WAREHOUSE_SIMULATION_PAYLOAD_PANEL_HH_
