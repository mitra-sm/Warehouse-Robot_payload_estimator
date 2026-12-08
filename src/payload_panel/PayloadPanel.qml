import QtQuick 2.9
import QtQuick.Controls 2.2
import QtQuick.Layouts 1.3

Rectangle {
  id: root
  Layout.minimumWidth: 300
  Layout.minimumHeight: 250
  anchors.fill: parent
  color: "#f2ffffff"
  radius: 4

  ColumnLayout {
    anchors.fill: parent
    anchors.margins: 10
    spacing: 4

    Text {
      text: "PAYLOAD MASS ESTIMATE"
      font.pixelSize: 12
      font.bold: true
      color: "#555555"
    }

    Text {
      text: PayloadPanel.massText
      font.pixelSize: 34
      font.bold: true
      color: "#202020"
    }

    Text {
      text: PayloadPanel.detailText
      font.pixelSize: 12
      color: "#555555"
    }

    Rectangle {
      Layout.fillWidth: true
      Layout.preferredHeight: 34
      radius: 4
      color: PayloadPanel.zoneColor
      Text {
        anchors.centerIn: parent
        text: PayloadPanel.zoneText
        font.pixelSize: 16
        font.bold: true
        color: "white"
      }
    }

    RowLayout {
      spacing: 8
      Rectangle {
        id: lamp
        width: 16
        height: 16
        radius: 8
        border.color: "#606060"
        color: PayloadPanel.lightColor
        // blink like the robot headlights while the estimate is not final
        SequentialAnimation on opacity {
          running: PayloadPanel.lightBlink
          loops: Animation.Infinite
          onRunningChanged: if (!running) lamp.opacity = 1.0
          NumberAnimation { to: 0.2; duration: 250 }
          NumberAnimation { to: 1.0; duration: 250 }
        }
      }
      Text {
        text: "headlights: " + PayloadPanel.lightText
        font.pixelSize: 12
        color: "#303030"
      }
    }

    Text {
      Layout.fillWidth: true
      visible: PayloadPanel.warningText !== ""
      text: "⚠ " + PayloadPanel.warningText
      wrapMode: Text.WordWrap
      font.pixelSize: 12
      font.bold: true
      color: "#c62828"
    }

    RowLayout {
      Layout.fillWidth: true
      Text {
        Layout.fillWidth: true
        text: "mission phase: " + PayloadPanel.phaseText
        font.pixelSize: 12
        color: "#555555"
      }
      // camera zooms to the parked robot automatically when the mission is
      // done; this replays it (e.g. after moving the view)
      Button {
        text: "View robot"
        font.pixelSize: 11
        implicitHeight: 28
        onClicked: PayloadPanel.ViewRobot()
      }
    }
  }
}
