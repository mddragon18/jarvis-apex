import QtQuick

Item {
    id: guidanceRoot

    signal walkthroughAdvanced(int stepIndex, int totalSteps)
    signal walkthroughCompleted()

    property var annotations: []
    property var walkthroughSteps: []
    property int walkthroughIndex: -1
    property string walkthroughId: ""
    property var themeColors: ({
        bg: "#101315",
        fg: "#cacccc",
        muted: "#6e747a",
        accent: "#798186",
        danger: "#de6145"
    })

    readonly property color bgCol: Qt.color(themeColors.bg || "#101315")
    readonly property color fgCol: Qt.color(themeColors.fg || "#cacccc")
    readonly property color mutedCol: Qt.color(themeColors.muted || "#6e747a")
    readonly property color accentCol: Qt.color(themeColors.accent || "#798186")

    readonly property int walkthroughTotal: Array.isArray(walkthroughSteps) ? walkthroughSteps.length : 0
    readonly property bool walkthroughActive: walkthroughTotal > 0 && walkthroughIndex >= 0 && walkthroughIndex < walkthroughTotal
    readonly property var activeStep: walkthroughActive ? walkthroughSteps[walkthroughIndex] : null

    readonly property bool hasSpotlight: {
        if (walkthroughActive) return true;
        for (let i = 0; i < annotations.length; ++i) {
            if (annotations[i] && annotations[i].spotlight) return true;
        }
        return false;
    }

    function startWalkthrough(steps, id) {
        if (!Array.isArray(steps) || steps.length === 0) {
            stopWalkthrough();
            return;
        }
        walkthroughId = String(id || ("wt_" + Date.now()));
        walkthroughSteps = steps;
        walkthroughIndex = 0;
        spotlightCanvas.requestPaint();
        wtArrowCanvas.requestPaint();
    }

    function advanceWalkthrough() {
        if (!walkthroughActive) return false;
        const nextIdx = walkthroughIndex + 1;
        if (nextIdx >= walkthroughTotal) {
            walkthroughIndex = -1;
            walkthroughSteps = [];
            spotlightCanvas.requestPaint();
            guidanceRoot.walkthroughCompleted();
            return true;
        }
        walkthroughIndex = nextIdx;
        spotlightCanvas.requestPaint();
        wtArrowCanvas.requestPaint();
        guidanceRoot.walkthroughAdvanced(nextIdx, walkthroughTotal);
        return true;
    }

    function setWalkthroughStep(idx) {
        const i = Number(idx);
        if (!Array.isArray(walkthroughSteps) || walkthroughTotal === 0) return false;
        if (i >= walkthroughTotal) {
            walkthroughIndex = -1;
            walkthroughSteps = [];
            spotlightCanvas.requestPaint();
            guidanceRoot.walkthroughCompleted();
            return true;
        }
        if (i < 0) {
            stopWalkthrough();
            return false;
        }
        walkthroughIndex = i;
        spotlightCanvas.requestPaint();
        wtArrowCanvas.requestPaint();
        return true;
    }

    function stopWalkthrough() {
        walkthroughIndex = -1;
        walkthroughSteps = [];
        walkthroughId = "";
        spotlightCanvas.requestPaint();
    }

    function isPointInActiveStep(px, py) {
        if (!activeStep) return false;
        const cx = Number(activeStep.x || 0);
        const cy = Number(activeStep.y || 0);
        const rw = Math.max(44, (Number(activeStep.w) || 56) + 26);
        const rh = Math.max(44, (Number(activeStep.h) || 56) + 22);
        return px >= (cx - rw / 2) && px <= (cx + rw / 2)
            && py >= (cy - rh / 2) && py <= (cy + rh / 2);
    }

    function handlePointerClick(px, py) {
        if (isPointInActiveStep(px, py)) {
            return advanceWalkthrough();
        }
        return false;
    }

    onAnnotationsChanged: spotlightCanvas.requestPaint()
    onWalkthroughIndexChanged: {
        spotlightCanvas.requestPaint();
        wtArrowCanvas.requestPaint();
    }
    onWalkthroughStepsChanged: {
        spotlightCanvas.requestPaint();
        wtArrowCanvas.requestPaint();
    }
    onWidthChanged: {
        spotlightCanvas.requestPaint();
        wtArrowCanvas.requestPaint();
    }
    onHeightChanged: {
        spotlightCanvas.requestPaint();
        wtArrowCanvas.requestPaint();
    }

    // Subtle Spotlight Dim Scrim with smooth cutouts around spotlighted targets & active walkthrough step
    Canvas {
        id: spotlightCanvas
        anchors.fill: parent
        visible: guidanceRoot.hasSpotlight
        opacity: visible ? 1.0 : 0.0
        Behavior on opacity { NumberAnimation { duration: 90; easing.type: Easing.OutCubic } }

        onPaint: {
            const ctx = getContext("2d");
            ctx.clearRect(0, 0, width, height);
            if (!guidanceRoot.hasSpotlight) return;

            ctx.save();
            ctx.fillStyle = "rgba(0, 0, 0, 0.22)";
            ctx.fillRect(0, 0, width, height);

            ctx.globalCompositeOperation = "destination-out";

            if (guidanceRoot.activeStep) {
                const st = guidanceRoot.activeStep;
                const rw = Math.max(48, (Number(st.w) || 56) + 34);
                const rh = Math.max(48, (Number(st.h) || 56) + 30);
                const rx = Number(st.x || 0) - rw / 2;
                const ry = Number(st.y || 0) - rh / 2;
                const rad = st.kind === "box" ? 14 : Math.min(rw, rh) / 2;
                ctx.beginPath();
                if (st.kind === "box") {
                    ctx.roundedRect(rx, ry, rw, rh, rad, rad);
                } else {
                    ctx.ellipse(rx, ry, rw, rh);
                }
                ctx.fillStyle = "rgba(0, 0, 0, 1.0)";
                ctx.fill();
            }

            for (let i = 0; i < guidanceRoot.annotations.length; ++i) {
                const ann = guidanceRoot.annotations[i];
                if (!ann) continue;
                const rw = Math.max(44, (ann.w || 56) + 34);
                const rh = Math.max(44, (ann.h || 56) + 30);
                const rx = Number(ann.x || 0) - rw / 2;
                const ry = Number(ann.y || 0) - rh / 2;
                const rad = ann.kind === "box" ? 14 : Math.min(rw, rh) / 2;

                ctx.beginPath();
                if (ann.kind === "box") {
                    ctx.roundedRect(rx, ry, rw, rh, rad, rad);
                } else {
                    ctx.ellipse(rx, ry, rw, rh);
                }
                ctx.fillStyle = "rgba(0, 0, 0, 1.0)";
                ctx.fill();
            }
            ctx.restore();
        }
    }

    // Active Multi-Step Walkthrough Spotlight (<100ms smooth transition between steps)
    Item {
        id: wtLayer
        anchors.fill: parent
        visible: guidanceRoot.walkthroughActive

        readonly property var st: guidanceRoot.activeStep || ({})
        readonly property real targetCx: Number(st.x || 0)
        readonly property real targetCy: Number(st.y || 0)
        readonly property real targetW: Math.max(48, (Number(st.w) || 56) + 22)
        readonly property real targetH: Math.max(48, (Number(st.h) || 56) + 18)
        readonly property real fromX: st.fromX !== undefined ? Number(st.fromX) : (st.from_x !== undefined ? Number(st.from_x) : -1)
        readonly property real fromY: st.fromY !== undefined ? Number(st.fromY) : (st.from_y !== undefined ? Number(st.from_y) : -1)
        readonly property color accent: (st.color && String(st.color).length > 0) ? Qt.color(st.color) : guidanceRoot.accentCol
        readonly property string labelText: String(st.label || "")
        readonly property string hintText: String(st.hint || "")
        readonly property string kindText: String(st.kind || "ring")

        // Animated spotlight center/size (<100ms = 85ms OutCubic)
        property real animCx: targetCx
        property real animCy: targetCy
        property real animW: targetW
        property real animH: targetH

        Behavior on animCx { NumberAnimation { duration: 85; easing.type: Easing.OutCubic } }
        Behavior on animCy { NumberAnimation { duration: 85; easing.type: Easing.OutCubic } }
        Behavior on animW { NumberAnimation { duration: 85; easing.type: Easing.OutCubic } }
        Behavior on animH { NumberAnimation { duration: 85; easing.type: Easing.OutCubic } }

        onAnimCxChanged: {
            if (visible) {
                spotlightCanvas.requestPaint();
                wtArrowCanvas.requestPaint();
            }
        }
        onAnimCyChanged: {
            if (visible) {
                spotlightCanvas.requestPaint();
                wtArrowCanvas.requestPaint();
            }
        }

        // Pulsing halo ring
        Rectangle {
            x: wtLayer.animCx - (wtLayer.animW + 16) / 2
            y: wtLayer.animCy - (wtLayer.animH + 16) / 2
            width: wtLayer.animW + 16
            height: wtLayer.animH + 16
            radius: wtLayer.kindText === "box" ? 13 : Math.min(width, height) / 2
            color: "transparent"
            border.color: wtLayer.accent
            border.width: 1.5
            opacity: 0.45

            SequentialAnimation on scale {
                running: wtLayer.visible
                loops: Animation.Infinite
                NumberAnimation { from: 0.96; to: 1.12; duration: 720; easing.type: Easing.InOutSine }
                NumberAnimation { from: 1.12; to: 0.96; duration: 720; easing.type: Easing.InOutSine }
            }
        }

        // Core crisp ring / box
        Rectangle {
            x: wtLayer.animCx - wtLayer.animW / 2
            y: wtLayer.animCy - wtLayer.animH / 2
            width: wtLayer.animW
            height: wtLayer.animH
            radius: wtLayer.kindText === "box" ? 10 : Math.min(width, height) / 2
            color: Qt.rgba(wtLayer.accent.r, wtLayer.accent.g, wtLayer.accent.b, 0.14)
            border.color: wtLayer.accent
            border.width: 2.5
        }

        // Quadratic Bezier pointer arrow from previous step or explicit fromX/fromY
        Canvas {
            id: wtArrowCanvas
            visible: wtLayer.visible && wtLayer.fromX >= 0 && wtLayer.fromY >= 0
            anchors.fill: parent

            onVisibleChanged: requestPaint()
            onPaint: {
                if (!visible) return;
                const ctx = getContext("2d");
                ctx.clearRect(0, 0, width, height);

                const sx = wtLayer.fromX;
                const sy = wtLayer.fromY;
                const ex = wtLayer.animCx;
                const ey = wtLayer.animCy - wtLayer.animH / 2 - 6;
                const mx = (sx + ex) / 2;
                const my = Math.min(sy, ey) - 42;

                ctx.save();
                ctx.strokeStyle = wtLayer.accent;
                ctx.fillStyle = wtLayer.accent;
                ctx.lineWidth = 2.5;
                ctx.lineCap = "round";

                ctx.beginPath();
                ctx.moveTo(sx, sy);
                ctx.quadraticCurveTo(mx, my, ex, ey);
                ctx.stroke();

                const angle = Math.atan2(ey - my, ex - mx);
                const headLen = 10;
                ctx.beginPath();
                ctx.moveTo(ex, ey);
                ctx.lineTo(ex - headLen * Math.cos(angle - Math.PI / 6), ey - headLen * Math.sin(angle - Math.PI / 6));
                ctx.lineTo(ex - headLen * Math.cos(angle + Math.PI / 6), ey - headLen * Math.sin(angle + Math.PI / 6));
                ctx.closePath();
                ctx.fill();
                ctx.restore();
            }
        }

        // Walkthrough step card pill (step badge + label + optional hint)
        Rectangle {
            id: wtPill
            x: Math.max(12, Math.min(guidanceRoot.width - width - 12, wtLayer.animCx - width / 2))
            y: (wtLayer.animCy - wtLayer.animH / 2 - height - 10) > 12
                ? (wtLayer.animCy - wtLayer.animH / 2 - height - 10)
                : (wtLayer.animCy + wtLayer.animH / 2 + 12)
            width: Math.max(140, wtPillCol.implicitWidth + 22)
            height: wtPillCol.implicitHeight + 14
            radius: 14
            color: Qt.rgba(guidanceRoot.bgCol.r, guidanceRoot.bgCol.g, guidanceRoot.bgCol.b, 0.92)
            border.color: Qt.rgba(wtLayer.accent.r, wtLayer.accent.g, wtLayer.accent.b, 0.80)
            border.width: 1

            Column {
                id: wtPillCol
                anchors.centerIn: parent
                spacing: 3

                Row {
                    spacing: 7

                    Rectangle {
                        height: 18
                        width: wtStepTxt.implicitWidth + 10
                        radius: 9
                        color: wtLayer.accent
                        anchors.verticalCenter: parent.verticalCenter

                        Text {
                            id: wtStepTxt
                            anchors.centerIn: parent
                            text: (guidanceRoot.walkthroughIndex + 1) + "/" + guidanceRoot.walkthroughTotal
                            color: guidanceRoot.bgCol
                            font.pixelSize: 10
                            font.weight: Font.Bold
                        }
                    }

                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: wtLayer.labelText.length > 0 ? wtLayer.labelText : ("Step " + (guidanceRoot.walkthroughIndex + 1))
                        color: guidanceRoot.fgCol
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                    }
                }

                Text {
                    visible: wtLayer.hintText.length > 0
                    text: wtLayer.hintText
                    color: guidanceRoot.mutedCol
                    font.pixelSize: 10
                }
            }
        }
    }

    // Standard standalone annotations
    Repeater {
        model: guidanceRoot.annotations

        Item {
            id: annItem
            readonly property var ann: modelData
            readonly property real cx: Number(ann.x || 0)
            readonly property real cy: Number(ann.y || 0)
            readonly property real rw: Math.max(44, (ann.w || 56) + 22)
            readonly property real rh: Math.max(44, (ann.h || 56) + 18)
            readonly property color accent: (ann.color && String(ann.color).length > 0)
                ? Qt.color(ann.color)
                : guidanceRoot.accentCol

            anchors.fill: parent

            // Pulsing outer halo
            Rectangle {
                id: halo
                x: annItem.cx - (annItem.rw + 14) / 2
                y: annItem.cy - (annItem.rh + 14) / 2
                width: annItem.rw + 14
                height: annItem.rh + 14
                radius: ann.kind === "box" ? 12 : Math.min(width, height) / 2
                color: "transparent"
                border.color: annItem.accent
                border.width: 1.5
                opacity: 0.42

                SequentialAnimation on scale {
                    loops: Animation.Infinite
                    NumberAnimation { from: 0.97; to: 1.10; duration: 750; easing.type: Easing.InOutSine }
                    NumberAnimation { from: 1.10; to: 0.97; duration: 750; easing.type: Easing.InOutSine }
                }
            }

            // Crisp callout ring / box
            Rectangle {
                id: coreRing
                x: annItem.cx - annItem.rw / 2
                y: annItem.cy - annItem.rh / 2
                width: annItem.rw
                height: annItem.rh
                radius: ann.kind === "box" ? 10 : Math.min(width, height) / 2
                color: Qt.rgba(annItem.accent.r, annItem.accent.g, annItem.accent.b, 0.12)
                border.color: annItem.accent
                border.width: 2.5
            }

            // Optional pointer Bezier arrow from (fromX, fromY) -> ring edge with crisp arrowhead
            Canvas {
                id: arrowCanvas
                visible: Number(ann.fromX) >= 0 && Number(ann.fromY) >= 0
                anchors.fill: parent

                onVisibleChanged: requestPaint()
                onWidthChanged: requestPaint()
                onHeightChanged: requestPaint()
                Component.onCompleted: requestPaint()

                onPaint: {
                    if (!visible) return;
                    const ctx = getContext("2d");
                    ctx.clearRect(0, 0, width, height);

                    const sx = Number(ann.fromX);
                    const sy = Number(ann.fromY);
                    const ex = annItem.cx;
                    const ey = annItem.cy - annItem.rh / 2 - 5;
                    const mx = (sx + ex) / 2;
                    const my = Math.min(sy, ey) - 44;

                    ctx.save();
                    ctx.strokeStyle = annItem.accent;
                    ctx.fillStyle = annItem.accent;
                    ctx.lineWidth = 2.5;
                    ctx.lineCap = "round";

                    ctx.beginPath();
                    ctx.moveTo(sx, sy);
                    ctx.quadraticCurveTo(mx, my, ex, ey);
                    ctx.stroke();

                    // Arrowhead along quadratic Bezier end tangent (ex - mx, ey - my)
                    const angle = Math.atan2(ey - my, ex - mx);
                    const headLen = 10;
                    ctx.beginPath();
                    ctx.moveTo(ex, ey);
                    ctx.lineTo(ex - headLen * Math.cos(angle - Math.PI / 6), ey - headLen * Math.sin(angle - Math.PI / 6));
                    ctx.lineTo(ex - headLen * Math.cos(angle + Math.PI / 6), ey - headLen * Math.sin(angle + Math.PI / 6));
                    ctx.closePath();
                    ctx.fill();
                    ctx.restore();
                }
            }

            // Callout label pill above/below target
            Rectangle {
                visible: String(ann.label || "") !== "" || String(ann.step || "") !== ""
                x: Math.max(12, Math.min(guidanceRoot.width - width - 12, annItem.cx - width / 2))
                y: (annItem.cy - annItem.rh / 2 - 38) > 12
                    ? (annItem.cy - annItem.rh / 2 - 38)
                    : (annItem.cy + annItem.rh / 2 + 10)
                width: labelRow.implicitWidth + 20
                height: 28
                radius: 14
                color: Qt.rgba(guidanceRoot.bgCol.r, guidanceRoot.bgCol.g, guidanceRoot.bgCol.b, 0.90)
                border.color: Qt.rgba(annItem.accent.r, annItem.accent.g, annItem.accent.b, 0.78)
                border.width: 1

                Row {
                    id: labelRow
                    anchors.centerIn: parent
                    spacing: 7

                    Rectangle {
                        visible: String(ann.step || "") !== ""
                        width: 18
                        height: 18
                        radius: 9
                        color: annItem.accent
                        anchors.verticalCenter: parent.verticalCenter
                        Text {
                            anchors.centerIn: parent
                            text: String(ann.step || "")
                            color: guidanceRoot.bgCol
                            font.pixelSize: 10
                            font.weight: Font.Bold
                        }
                    }

                    Text {
                        text: String(ann.label || "")
                        color: guidanceRoot.fgCol
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }
        }
    }
}
