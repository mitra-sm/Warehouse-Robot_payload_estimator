#include "PayloadPanel.hh"

#include <algorithm>
#include <cmath>
#include <variant>

#include <QColor>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMetaObject>

#include <ignition/common/Console.hh>
#include <ignition/gui/Application.hh>
#include <ignition/gui/GuiEvents.hh>
#include <ignition/gui/MainWindow.hh>
#include <ignition/math/Helpers.hh>
#include <ignition/math/Matrix4.hh>
#include <ignition/math/Quaternion.hh>
#include <ignition/math/Vector3.hh>
#include <ignition/plugin/Register.hh>
#include <ignition/rendering/RenderingIface.hh>
#include <ignition/rendering/Scene.hh>
#include <ignition/rendering/Visual.hh>

namespace estimation_group_6_project
{

PayloadPanel::PayloadPanel() = default;

void PayloadPanel::LoadConfig(const tinyxml2::XMLElement * _pluginElem)
{
  if (this->title.empty()) {
    this->title = "Payload estimate";
  }
  if (_pluginElem) {
    if (auto elem = _pluginElem->FirstChildElement("topic")) {
      if (elem->GetText()) {
        this->topic = elem->GetText();
      }
    }
    if (auto elem = _pluginElem->FirstChildElement("zoom_on_done")) {
      elem->QueryBoolText(&this->zoomOnDone);
    }
    if (auto elem = _pluginElem->FirstChildElement("zoom_target")) {
      if (elem->GetText()) {
        this->zoomTarget = elem->GetText();
      }
    }
    if (auto elem = _pluginElem->FirstChildElement("zoom_duration")) {
      elem->QueryDoubleText(&this->zoomDuration);
    }
    if (auto elem = _pluginElem->FirstChildElement("zoom_front")) {
      elem->QueryDoubleText(&this->zoomFront);
    }
    if (auto elem = _pluginElem->FirstChildElement("zoom_side")) {
      elem->QueryDoubleText(&this->zoomSide);
    }
    if (auto elem = _pluginElem->FirstChildElement("zoom_height")) {
      elem->QueryDoubleText(&this->zoomHeight);
    }
  }

  // The 3D view sends a Render event every frame (from the render thread).
  auto mainWindow = ignition::gui::App() ?
    ignition::gui::App()->findChild<ignition::gui::MainWindow *>() : nullptr;
  if (mainWindow) {
    mainWindow->installEventFilter(this);
  } else {
    ignwarn << "PayloadPanel: no main window, camera zoom disabled\n";
  }
  if (!this->node.Subscribe(this->topic, &PayloadPanel::OnMsg, this)) {
    ignerr << "PayloadPanel: failed to subscribe to [" << this->topic << "]\n";
  } else {
    ignmsg << "PayloadPanel: listening on [" << this->topic << "]\n";
  }
}

// Transport thread -> hand the string to the Qt (GUI) thread.
void PayloadPanel::OnMsg(const ignition::msgs::StringMsg & _msg)
{
  QMetaObject::invokeMethod(
    this, "OnStatus", Qt::QueuedConnection,
    Q_ARG(QString, QString::fromStdString(_msg.data())));
}

void PayloadPanel::OnStatus(const QString & _json)
{
  const QJsonObject o = QJsonDocument::fromJson(_json.toUtf8()).object();
  if (o.isEmpty()) {
    return;
  }
  const QString phase = o.value("phase").toString("-");
  const bool final = o.value("final").toBool(false);
  const double threshold = o.value("threshold").toDouble(5.0);
  const QJsonValue rls = o.value("rls");

  // Robot parked: zoom the observer camera onto it (once per mission).
  if (phase == "done" && this->phaseText != "done" && this->zoomOnDone) {
    this->ViewRobot();
  }
  this->phaseText = phase;

  const QJsonArray light = o.value("light").toArray();
  if (light.size() == 3) {
    this->lightColor = QColor::fromRgbF(
      light[0].toDouble(), light[1].toDouble(), light[2].toDouble()).name();
  }
  this->lightText = o.value("light_text").toString(this->lightText);
  this->lightBlink = o.value("blink").toBool(false);
  this->warningText = o.value("warning").toString();

  if (final) {
    const double m = o.value("mass").toDouble(NAN);
    const double s = o.value("std").toDouble(NAN);
    const QString est = o.value("estimator").toString();
    const QString zone = o.value("zone").toString();
    this->massText = QString::number(m, 'f', 2) + " kg";
    this->detailText = std::isfinite(s) ?
      QString("± %1 kg (1σ, %2)").arg(s, 0, 'f', 2).arg(est) : est;
    if (zone == "red") {
      this->zoneText = QString("RED ZONE  (m > %1 kg)").arg(threshold, 0, 'g', 3);
      this->zoneColor = "#d92626";
    } else {
      this->zoneText = QString("GREEN ZONE  (m ≤ %1 kg)").arg(threshold, 0, 'g', 3);
      this->zoneColor = "#26b326";
    }
  } else if (rls.isDouble()) {
    this->massText = QString::number(rls.toDouble(), 'f', 2) + " kg";
    this->detailText = "live recursive estimate (calibrating...)";
    this->zoneText = "ESTIMATING";
    this->zoneColor = "#9e9e9e";
  } else {
    this->massText = "--.-- kg";
    this->detailText = "waiting for the estimator...";
    this->zoneText = "NOT DECIDED";
    this->zoneColor = "#9e9e9e";
  }
  emit this->Updated();
}

void PayloadPanel::ViewRobot()
{
  std::lock_guard<std::mutex> lock(this->zoomMutex);
  this->zoomRequested = true;
}

bool PayloadPanel::eventFilter(QObject * _obj, QEvent * _event)
{
  if (_event->type() == ignition::gui::events::Render::kType) {
    this->OnRender();
  }
  return QObject::eventFilter(_obj, _event);
}

// Close three-quarter front view of the target model: zoom_front ahead of it,
// zoom_side to the side that faces the arena centre (away from the walls),
// zoom_height up, looking at the robot body.
bool PayloadPanel::ComputeZoomTarget(ignition::math::Pose3d & _target)
{
  auto scene = this->camera->Scene();
  auto robot = scene ? scene->VisualByName(this->zoomTarget) : nullptr;
  if (!robot) {
    return false;
  }
  const auto p = robot->WorldPosition();
  const double yaw = robot->WorldRotation().Yaw();
  const ignition::math::Vector3d fwd(std::cos(yaw), std::sin(yaw), 0.0);
  const ignition::math::Vector3d left(-std::sin(yaw), std::cos(yaw), 0.0);
  const ignition::math::Vector3d toCentre(-p.X(), -p.Y(), 0.0);
  const double side = left.Dot(toCentre) >= 0.0 ? 1.0 : -1.0;

  ignition::math::Vector3d eye = p + fwd * this->zoomFront +
    left * (side * this->zoomSide);
  // stay inside the 20 m x 15 m warehouse walls
  eye.X(ignition::math::clamp(eye.X(), -9.3, 9.3));
  eye.Y(ignition::math::clamp(eye.Y(), -6.8, 6.8));
  eye.Z(this->zoomHeight);
  const ignition::math::Vector3d look(p.X(), p.Y(), p.Z() + 0.25);

  _target = ignition::math::Matrix4d::LookAt(
    eye, look, ignition::math::Vector3d::UnitZ).Pose();
  return true;
}

void PayloadPanel::OnRender()
{
  if (!this->camera) {
    auto scene = ignition::rendering::sceneFromFirstRenderEngine();
    if (!scene) {
      return;
    }
    for (unsigned int i = 0; i < scene->NodeCount(); ++i) {
      auto cam = std::dynamic_pointer_cast<ignition::rendering::Camera>(
        scene->NodeByIndex(i));
      if (cam && cam->HasUserData("user-camera")) {
        auto v = cam->UserData("user-camera");
        if (std::holds_alternative<bool>(v) && std::get<bool>(v)) {
          this->camera = cam;
          break;
        }
      }
    }
    if (!this->camera) {
      return;
    }
  }

  bool start = false;
  {
    std::lock_guard<std::mutex> lock(this->zoomMutex);
    if (this->zoomRequested) {
      ignition::math::Pose3d target;
      if (this->ComputeZoomTarget(target)) {
        this->zoomRequested = false;
        this->startPose = this->camera->WorldPose();
        this->endPose = target;
        start = true;
      }
    }
  }
  if (start) {
    this->animating = true;
    this->animStart = std::chrono::steady_clock::now();
  }
  if (!this->animating) {
    return;
  }

  const double t = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - this->animStart).count();
  const double s = std::clamp(t / std::max(this->zoomDuration, 1e-3), 0.0, 1.0);
  const double e = s * s * (3.0 - 2.0 * s);   // smoothstep ease-in/out

  const auto pos = this->startPose.Pos() + (this->endPose.Pos() - this->startPose.Pos()) * e;
  const auto rot = ignition::math::Quaterniond::Slerp(
    e, this->startPose.Rot(), this->endPose.Rot(), true);
  this->camera->SetWorldPose(ignition::math::Pose3d(pos, rot));
  if (s >= 1.0) {
    this->animating = false;
  }
}

}  // namespace estimation_group_6_project

IGNITION_ADD_PLUGIN(estimation_group_6_project::PayloadPanel, ignition::gui::Plugin)
