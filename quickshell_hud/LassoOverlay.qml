import QtQuick

Item {
    id: lassoRoot

    signal lassoSelected(int x, int y, int w, int h, string mode)
    signal lassoCancelled()

    property bool active: false
    property bool holdingFlash: false
    property int logicalWidth: 2560
    property int logicalHeight: 1440
    property var themeColors: ({
        bg: "#101315",
        fg: "#cacccc",
        muted: "#6e747a",
        accent: "#38bdf8",
        danger: "#de6145"
    })

    // Live drag coordinates (in overlay logical pixels)
    property bool dragging: false
    property real startX: 0
    property real startY: 0
    property real curX: 0
    property real curY: 0

    // Normalized ROI rect
    property real selX: 0
    property real selY: 0
    property real selW: 0
    property real selH: 0

    readonly property alias hitTarget: lassoHitBox
    readonly property color bgCol: Qt.color(themeColors.bg || "#101315")
    readonly property color fgCol: Qt.color(themeColors.fg || "#cacccc")
    readonly property color mutedCol: Qt.color(themeColors.muted || "#6e747a")
    readonly property color accentCol: Qt.color(themeColors.accent || "#38bdf8")

    readonly property bool isVisible: active || holdingFlash
    readonly property bool hasRect: selW > 0 && selH > 0

    function normalizeAndScale(x1, y1, x2, y2, viewW, viewH) {
        const vw = Math.max(1, Number(viewW || width || logicalWidth));
        const vh = Math.max(1, Number(viewH || height || logicalHeight));
        const lx = Math.max(0, Math.min(vw, Math.min(x1, x2)));
        const ly = Math.max(0, Math.min(vh, Math.min(y1, y2)));
        const rx = Math.max(0, Math.min(vw, Math.max(x1, x2)));
        const ry = Math.max(0, Math.min(vh, Math.max(y1, y2)));
        const rw = rx - lx;
        const rh = ry - ly;
        const sx = logicalWidth / vw;
        const sy = logicalHeight / vh;
        return {
            x: Math.round(lx * sx),
            y: Math.round(ly * sy),
            w: Math.round(rw * sx),
            h: Math.round(rh * sy),
            viewX: lx,
            viewY: ly,
            viewW: rw,
            viewH: rh
        };
    }

    function updateDragRect() {
        const lx = Math.max(0, Math.min(width, Math.min(startX, curX)));
        const ly = Math.max(0, Math.min(height, Math.min(startY, curY)));
        const rx = Math.max(0, Math.min(width, Math.max(startX, curX)));
        const ry = Math.max(0, Math.min(height, Math.max(startY, curY)));
        selX = lx;
        selY = ly;
        selW = rx - lx;
        selH = ry - ly;
        dimCanvas.requestPaint();
    }

    function resetSelection() {
        dragging = false;
        selX = 0;
        selY = 0;
        selW = 0;
        selH = 0;
        dimCanvas.requestPaint();
    }

    function flashRoi(rx, ry, rw, rh, durationMs) {
        const sx = width > 0 ? (width / Math.max(1, logicalWidth)) : 1.0;
        const sy = height > 0 ? (height / Math.max(1, logicalHeight)) : 1.0;
        selX = Math.max(0, rx * sx);
        selY = Math.max(0, ry * sy);
        selW = Math.max(2, rw * sx);
        selH = Math.max(2, rh * sy);
        holdingFlash = true;
        dimCanvas.requestPaint();
        flashTimer.interval = Math.max(400, Number(durationMs || 1800));
        flashTimer.restart();
    }

    function cancel() {
        flashTimer.stop();
        holdingFlash = false;
        resetSelection();
        if (active) {
            lassoRoot.lassoCancelled();
        }
    }

    onActiveChanged: {
        if (active) {
            flashTimer.stop();
            holdingFlash = false;
            resetSelection();
            Qt.callLater(function() {
                if (lassoRoot.active) {
                    lassoRoot.forceActiveFocus();
                }
            });
        } else if (!holdingFlash) {
            resetSelection();
        }
        dimCanvas.requestPaint();
    }

    onWidthChanged: dimCanvas.requestPaint()
    onHeightChanged: dimCanvas.requestPaint()

    anchors.fill: parent
    visible: isVisible
    focus: active

    Keys.onEscapePressed: lassoRoot.cancel()

    Timer {
        id: flashTimer
        interval: 1800
        repeat: false
        onTriggered: {
            lassoRoot.holdingFlash = false;
            lassoRoot.resetSelection();
        }
    }

    // Click-through mask: 0x0 when idle, full overlay when active
    Item {
        id: lassoHitBox
        x: 0
        y: 0
        width: lassoRoot.active ? lassoRoot.width : 0
        height: lassoRoot.active ? lassoRoot.height : 0
    }

    // Soft dim scrim with live destination-out cutout around the selected box
    Canvas {
        id: dimCanvas
        anchors.fill: parent
        visible: lassoRoot.isVisible
        opacity: lassoRoot.active ? 1.0 : 0.45

        Behavior on opacity { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }

        onPaint: {
            const ctx = getContext("2d");
            ctx.clearRect(0, 0, width, height);
            if (!lassoRoot.isVisible) return;

            ctx.save();
            if (lassoRoot.active) {
                ctx.fillStyle = "rgba(0, 0, 0, 0.34)";
                ctx.fillRect(0, 0, width, height);
            }
            if (lassoRoot.hasRect) {
                ctx.globalCompositeOperation = "destination-out";
                ctx.beginPath();
                ctx.roundedRect(lassoRoot.selX, lassoRoot.selY, lassoRoot.selW, lassoRoot.selH, 6, 6);
                ctx.fillStyle = "rgba(0, 0, 0, 1.0)";
                ctx.fill();
            }
            ctx.restore();
        }
    }

    // Glowing neon selection frame + corner reticles
    Item {
        id: selFrame
        visible: lassoRoot.hasRect
        x: lassoRoot.selX
        y: lassoRoot.selY
        width: lassoRoot.selW
        height: lassoRoot.selH

        // Outer soft neon glow
        Rectangle {
            anchors.fill: parent
            anchors.margins: -5
            radius: 10
            color: "transparent"
            border.width: 4
            border.color: Qt.rgba(lassoRoot.accentCol.r, lassoRoot.accentCol.g, lassoRoot.accentCol.b, 0.24)
        }

        Rectangle {
            anchors.fill: parent
            anchors.margins: -2
            radius: 8
            color: "transparent"
            border.width: 2
            border.color: Qt.rgba(lassoRoot.accentCol.r, lassoRoot.accentCol.g, lassoRoot.accentCol.b, 0.48)
        }

        // Crisp core border
        Rectangle {
            anchors.fill: parent
            radius: 6
            color: Qt.rgba(lassoRoot.accentCol.r, lassoRoot.accentCol.g, lassoRoot.accentCol.b, 0.06)
            border.width: 2
            border.color: lassoRoot.accentCol
        }

        // Corner accent ticks
        Rectangle { width: 12; height: 3; radius: 1.5; anchors.top: parent.top; anchors.left: parent.left; anchors.margins: -1; color: lassoRoot.fgCol }
        Rectangle { width: 3; height: 12; radius: 1.5; anchors.top: parent.top; anchors.left: parent.left; anchors.margins: -1; color: lassoRoot.fgCol }
        Rectangle { width: 12; height: 3; radius: 1.5; anchors.top: parent.top; anchors.right: parent.right; anchors.margins: -1; color: lassoRoot.fgCol }
        Rectangle { width: 3; height: 12; radius: 1.5; anchors.top: parent.top; anchors.right: parent.right; anchors.margins: -1; color: lassoRoot.fgCol }
        Rectangle { width: 12; height: 3; radius: 1.5; anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.margins: -1; color: lassoRoot.fgCol }
        Rectangle { width: 3; height: 12; radius: 1.5; anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.margins: -1; color: lassoRoot.fgCol }
        Rectangle { width: 12; height: 3; radius: 1.5; anchors.bottom: parent.bottom; anchors.right: parent.right; anchors.margins: -1; color: lassoRoot.fgCol }
        Rectangle { width: 3; height: 12; radius: 1.5; anchors.bottom: parent.bottom; anchors.right: parent.right; anchors.margins: -1; color: lassoRoot.fgCol }

        // Live dimensions badge
        Rectangle {
            id: dimBadge
            readonly property var scaled: lassoRoot.normalizeAndScale(
                lassoRoot.selX, lassoRoot.selY,
                lassoRoot.selX + lassoRoot.selW, lassoRoot.selY + lassoRoot.selH,
                lassoRoot.width, lassoRoot.height
            )
            visible: lassoRoot.selW > 20 || lassoRoot.selH > 20
            x: Math.max(0, Math.min(parent.width - width, 0))
            y: (selFrame.y > 30) ? -28 : (parent.height + 6)
            width: dimText.implicitWidth + 14
            height: 22
            radius: 11
            color: Qt.rgba(lassoRoot.bgCol.r, lassoRoot.bgCol.g, lassoRoot.bgCol.b, 0.90)
            border.width: 1
            border.color: Qt.rgba(lassoRoot.accentCol.r, lassoRoot.accentCol.g, lassoRoot.accentCol.b, 0.72)

            Text {
                id: dimText
                anchors.centerIn: parent
                text: dimBadge.scaled.w + " × " + dimBadge.scaled.h
                color: lassoRoot.fgCol
                font.family: "monospace"
                font.pixelSize: 11
                font.weight: Font.Medium
            }
        }
    }

    // Minimal floating hint pill while selecting
    Rectangle {
        visible: lassoRoot.active
        anchors.top: parent.top
        anchors.topMargin: 28
        anchors.horizontalCenter: parent.horizontalCenter
        width: hintRow.implicitWidth + 24
        height: 32
        radius: 16
        color: Qt.rgba(lassoRoot.bgCol.r, lassoRoot.bgCol.g, lassoRoot.bgCol.b, 0.88)
        border.width: 1
        border.color: Qt.rgba(lassoRoot.accentCol.r, lassoRoot.accentCol.g, lassoRoot.accentCol.b, 0.55)

        Row {
            id: hintRow
            anchors.centerIn: parent
            spacing: 8

            Rectangle {
                width: 7
                height: 7
                radius: 3.5
                anchors.verticalCenter: parent.verticalCenter
                color: lassoRoot.accentCol
            }

            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: "Point & Lasso · Drag a region or click a spot · Esc to cancel"
                color: lassoRoot.fgCol
                font.pixelSize: 12
                font.weight: Font.Medium
            }
        }
    }

    // Interactive capture area (only active when lassoActive == true)
    MouseArea {
        id: dragArea
        anchors.fill: parent
        enabled: lassoRoot.active
        hoverEnabled: true
        acceptedButtons: Qt.LeftButton | Qt.RightButton
        cursorShape: Qt.CrossCursor

        onPressed: mouse => {
            if (mouse.button === Qt.RightButton) {
                lassoRoot.cancel();
                return;
            }
            lassoRoot.dragging = true;
            lassoRoot.startX = mouse.x;
            lassoRoot.startY = mouse.y;
            lassoRoot.curX = mouse.x;
            lassoRoot.curY = mouse.y;
            lassoRoot.updateDragRect();
        }

        onPositionChanged: mouse => {
            if (!lassoRoot.dragging) return;
            lassoRoot.curX = mouse.x;
            lassoRoot.curY = mouse.y;
            lassoRoot.updateDragRect();
        }

        onReleased: mouse => {
            if (mouse.button === Qt.RightButton || !lassoRoot.dragging) return;
            lassoRoot.curX = mouse.x;
            lassoRoot.curY = mouse.y;
            lassoRoot.dragging = false;
            lassoRoot.updateDragRect();

            const roi = lassoRoot.normalizeAndScale(
                lassoRoot.startX, lassoRoot.startY,
                lassoRoot.curX, lassoRoot.curY,
                lassoRoot.width, lassoRoot.height
            );

            if (roi.w < 12 && roi.h < 12) {
                // Point mode: emit a 96x96 box centered on the clicked point
                const half = 48;
                const px = Math.max(0, Math.min(lassoRoot.logicalWidth - half * 2, roi.x - half));
                const py = Math.max(0, Math.min(lassoRoot.logicalHeight - half * 2, roi.y - half));
                lassoRoot.flashRoi(px, py, half * 2, half * 2, 1600);
                lassoRoot.lassoSelected(px, py, half * 2, half * 2, "point");
            } else {
                lassoRoot.flashRoi(roi.x, roi.y, roi.w, roi.h, 2200);
                lassoRoot.lassoSelected(roi.x, roi.y, roi.w, roi.h, "region");
            }
        }
    }
}
