import QtQuick

Item {
    id: ghostRoot
    property var ghostState: ({ visible: false, x: 0, y: 0, clicking: false, label: "" })
    property var themeColors: ({
        bg: "#101315",
        fg: "#cacccc",
        muted: "#6e747a",
        accent: "#798186",
        danger: "#de6145"
    })

    readonly property color bgCol: Qt.color(themeColors.bg || "#101315")
    readonly property color fgCol: Qt.color(themeColors.fg || "#cacccc")
    readonly property color accentCol: Qt.color(themeColors.accent || "#798186")

    // Click ripple
    Rectangle {
        id: ripple
        visible: Boolean(ghostRoot.ghostState.visible) && Boolean(ghostRoot.ghostState.clicking)
        x: pointerDot.x + pointerDot.width / 2 - width / 2
        y: pointerDot.y + pointerDot.height / 2 - height / 2
        width: 48
        height: 48
        radius: 24
        color: "transparent"
        border.color: ghostRoot.accentCol
        border.width: 2
        opacity: 0.85

        SequentialAnimation on scale {
            running: ripple.visible
            loops: Animation.Infinite
            NumberAnimation { from: 0.4; to: 1.35; duration: 420; easing.type: Easing.OutQuad }
        }
    }

    // Smooth theme-matched translucent AI cursor
    Rectangle {
        id: pointerDot
        visible: Boolean(ghostRoot.ghostState.visible)
        x: (Number(ghostRoot.ghostState.x) || 0) - width / 2
        y: (Number(ghostRoot.ghostState.y) || 0) - height / 2
        width: 18
        height: 18
        radius: 9
        color: Qt.rgba(ghostRoot.accentCol.r, ghostRoot.accentCol.g, ghostRoot.accentCol.b, 0.58)
        border.color: Qt.rgba(ghostRoot.fgCol.r, ghostRoot.fgCol.g, ghostRoot.fgCol.b, 0.90)
        border.width: 1.5

        Behavior on x { NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }
        Behavior on y { NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }
    }

    // Optional mini label pill beside the ghost cursor
    Rectangle {
        id: labelPill
        readonly property string labelText: String(ghostRoot.ghostState.label || "")
        visible: Boolean(ghostRoot.ghostState.visible) && labelText.length > 0
        x: pointerDot.x + pointerDot.width + 8
        y: pointerDot.y + pointerDot.height / 2 - height / 2
        width: labelTxt.implicitWidth + 16
        height: 22
        radius: 11
        color: Qt.rgba(ghostRoot.bgCol.r, ghostRoot.bgCol.g, ghostRoot.bgCol.b, 0.88)
        border.color: Qt.rgba(ghostRoot.fgCol.r, ghostRoot.fgCol.g, ghostRoot.fgCol.b, 0.18)
        border.width: 1

        Text {
            id: labelTxt
            anchors.centerIn: parent
            text: labelPill.labelText
            color: ghostRoot.fgCol
            font.pixelSize: 11
            font.weight: Font.Medium
        }
    }
}
