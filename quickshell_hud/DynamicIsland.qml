import QtQuick

Item {
    id: islandRoot

    signal dismissRequested()
    signal textSubmitted(string text)
    signal toggleInputRequested()
    signal undoRequested()
    signal toggleQuietRequested()
    signal toggleSentinelRequested()
    signal calibrateMicRequested()
    signal openLassoRequested()
    signal toggleControlCenterRequested()
    signal cancelItemRequested(string itemKind, string itemId)
    signal peekShadowRequested()
    signal hoverChanged(bool hovered)

    property var islandState: ({
        active: false,
        mode: "idle",
        text: "",
        toolName: "",
        agyJob: "",
        agyDetail: "",
        shadowCount: 0,
        waveform: 0.0,
        followupMs: 0,
        followupTick: 0
    })

    property var statusMeta: ({
        quietMode: false,
        sentinelEnabled: true,
        calibrating: false,
        calibStatus: "",
        micLevel: 0.0,
        audioMode: "",
        shadowCount: 0,
        shadowWindows: [],
        canUndo: false,
        undoLabel: ""
    })

    property var serviceHealth: ({
        strata: { ok: false, latency_ms: 0, detail: "" },
        edge: { ok: false, detail: "" },
        sentinel: { ok: false, detail: "" },
        cdp: { ok: false, detail: "" },
        hud: { ok: true, detail: "" }
    })

    property var activeItems: []
    property bool controlCenterOpen: false

    property var themeColors: ({
        bg: "#101315",
        fg: "#cacccc",
        muted: "#6e747a",
        accent: "#798186",
        danger: "#de6145"
    })

    property bool inputOpen: false
    property string liveCaption: ""

    readonly property alias hitTarget: hitBox

    readonly property bool isActive: Boolean(islandState.active)
    readonly property bool isVisible: isActive || inputOpen || controlCenterOpen
    readonly property string mode: String(islandState.mode || "idle")
    readonly property bool isListening: mode === "listening"
    readonly property bool isFollowup: mode === "followup"
    readonly property bool isBusy: mode === "thinking" || mode === "tool" || mode === "agy"
    readonly property bool isSpeaking: mode === "speaking"
    readonly property bool isHalted: mode === "halted"
    readonly property bool isDone: mode === "done"

    readonly property bool showLiveCaption: isListening && String(liveCaption || "").length > 0
    readonly property int effectiveShadowCount: Math.max(
        Number((statusMeta && statusMeta.shadowCount) || 0),
        Number((islandState && islandState.shadowCount) || 0)
    )
    readonly property bool isQuiet: Boolean(statusMeta && statusMeta.quietMode)
    readonly property bool isSentinelOn: statusMeta && statusMeta.sentinelEnabled !== undefined
        ? Boolean(statusMeta.sentinelEnabled)
        : true
    readonly property bool isCalibrating: Boolean(statusMeta && statusMeta.calibrating)
    readonly property string audioLabel: String((statusMeta && statusMeta.audioMode) || "")
    readonly property bool canUndo: Boolean(statusMeta && statusMeta.canUndo)
    readonly property real micVuLevel: Math.max(
        0.0,
        Math.min(
            1.0,
            Math.max(
                Number((statusMeta && statusMeta.micLevel) || 0.0),
                Number((islandState && islandState.waveform) || 0.0)
            )
        )
    )

    readonly property color bgCol: Qt.color(themeColors.bg || "#101315")
    readonly property color fgCol: Qt.color(themeColors.fg || "#cacccc")
    readonly property color mutedCol: Qt.color(themeColors.muted || "#6e747a")
    readonly property color accentCol: Qt.color(themeColors.accent || "#798186")
    readonly property color dangerCol: Qt.color(themeColors.danger || "#de6145")
    readonly property color okCol: "#34d399"
    readonly property color warnCol: "#f59e0b"

    readonly property bool isHovered: capsuleHover.hovered || ccHover.hovered || inputOpen || controlCenterOpen
    onIsHoveredChanged: islandRoot.hoverChanged(isHovered)

    onInputOpenChanged: {
        if (inputOpen) {
            Qt.callLater(function() {
                if (islandRoot.inputOpen) {
                    textInput.forceActiveFocus();
                }
            });
        } else {
            textInput.focus = false;
        }
    }

    property real phase: 0.0
    property real followupRatio: 0.0
    readonly property real breathePulse: 0.5 + 0.5 * Math.sin(phase * 0.72)

    function serviceColor(entry) {
        if (entry === true) return okCol;
        if (entry === false) return dangerCol;
        if (entry && typeof entry === "object") {
            if (entry.warn || entry.degraded) return warnCol;
            if (entry.ok === true) return okCol;
            if (entry.ok === false) return dangerCol;
        }
        return mutedCol;
    }

    function serviceTooltip(entry) {
        if (!entry || typeof entry !== "object") return "";
        const parts = [];
        if (entry.latency_ms !== undefined && Number(entry.latency_ms) > 0) {
            parts.push(Math.round(Number(entry.latency_ms)) + "ms");
        }
        if (entry.detail) parts.push(String(entry.detail));
        return parts.join(" · ");
    }

    implicitWidth: Math.max(pill.width, controlCenterOpen ? ccPanel.width : 0)
    implicitHeight: pill.height + (controlCenterOpen ? (ccPanel.height + 8) : 0)
    width: implicitWidth
    height: implicitHeight

    // Click-through mask is 0x0 when inactive & input/control-center closed
    Item {
        id: hitBox
        anchors.bottom: parent.bottom
        anchors.horizontalCenter: parent.horizontalCenter
        width: islandRoot.isVisible ? islandRoot.implicitWidth : 0
        height: islandRoot.isVisible ? islandRoot.implicitHeight : 0
    }

    // Smooth continuous phase clock only while visible and animating
    FrameAnimation {
        running: islandRoot.isActive && !islandRoot.inputOpen && (islandRoot.isListening || islandRoot.isFollowup || islandRoot.isBusy || islandRoot.isSpeaking)
        onTriggered: islandRoot.phase += frameTime * 5.2
    }

    // Adaptive follow-up hairline progress animation (5s / 10s / etc.)
    NumberAnimation {
        id: followupAnim
        target: islandRoot
        property: "followupRatio"
        from: 1.0
        to: 0.0
        duration: Math.max(500, Number(islandRoot.islandState.followupMs || 10000))
        easing.type: Easing.Linear
    }

    onIslandStateChanged: {
        const ms = Number(islandState.followupMs || 0);
        if (isFollowup && ms > 0) {
            if (_lastFollowupTick !== islandState.followupTick) {
                _lastFollowupTick = islandState.followupTick;
                followupAnim.stop();
                followupAnim.duration = ms;
                followupAnim.restart();
            }
        } else {
            followupAnim.stop();
            followupRatio = 0.0;
        }
    }
    property int _lastFollowupTick: -1

    // Interactive Control Center Popover (SUPER+ALT+J or right-click pill)
    Rectangle {
        id: ccPanel
        visible: islandRoot.controlCenterOpen
        opacity: islandRoot.controlCenterOpen ? 1.0 : 0.0
        anchors.bottom: pill.top
        anchors.bottomMargin: 8
        anchors.horizontalCenter: parent.horizontalCenter
        width: 390
        height: ccCol.implicitHeight + 24
        radius: 16
        clip: true
        color: Qt.rgba(islandRoot.bgCol.r, islandRoot.bgCol.g, islandRoot.bgCol.b, 0.94)
        border.width: 1
        border.color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.18)

        Behavior on opacity { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }

        HoverHandler {
            id: ccHover
        }

        // Subtle top glass sheen
        Rectangle {
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.leftMargin: 16
            anchors.rightMargin: 16
            height: 1
            color: Qt.rgba(1, 1, 1, 0.10)
        }

        Column {
            id: ccCol
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.margins: 12
            spacing: 10

            // Header
            Item {
                width: parent.width
                height: 20

                Row {
                    anchors.left: parent.left
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 7

                    Rectangle {
                        width: 6
                        height: 6
                        radius: 3
                        anchors.verticalCenter: parent.verticalCenter
                        color: islandRoot.accentCol
                    }

                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Jarvis Control Center"
                        color: islandRoot.fgCol
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                    }
                }

                Rectangle {
                    width: 20
                    height: 20
                    radius: 10
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    color: ccCloseMa.containsMouse
                        ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.14)
                        : "transparent"

                    Text {
                        anchors.centerIn: parent
                        text: "×"
                        color: ccCloseMa.containsMouse ? islandRoot.fgCol : islandRoot.mutedCol
                        font.pixelSize: 13
                    }

                    MouseArea {
                        id: ccCloseMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.toggleControlCenterRequested()
                    }
                }
            }

            // Live Mic VU Meter + 1-click 10s Desk Calibration
            Rectangle {
                width: parent.width
                height: 46
                radius: 10
                color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.05)
                border.width: 1
                border.color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.09)

                Column {
                    anchors.left: parent.left
                    anchors.right: calibBtn.left
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 10
                    anchors.rightMargin: 10
                    spacing: 5

                    Item {
                        width: parent.width
                        height: 14
                        Text {
                            anchors.left: parent.left
                            anchors.verticalCenter: parent.verticalCenter
                            text: islandRoot.isCalibrating ? "Calibrating desk mic..." : "Mic Input"
                            color: islandRoot.mutedCol
                            font.pixelSize: 10
                            font.weight: Font.Medium
                        }
                        Text {
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            text: Math.round(islandRoot.micVuLevel * 100) + "%"
                            color: islandRoot.fgCol
                            font.family: "monospace"
                            font.pixelSize: 10
                        }
                    }

                    Rectangle {
                        id: vuTrack
                        width: parent.width
                        height: 6
                        radius: 3
                        clip: true
                        color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.12)

                        Rectangle {
                            height: parent.height
                            radius: 3
                            width: Math.max(0, vuTrack.width * islandRoot.micVuLevel)
                            color: islandRoot.micVuLevel > 0.85
                                ? islandRoot.dangerCol
                                : islandRoot.micVuLevel > 0.60
                                    ? islandRoot.warnCol
                                    : islandRoot.accentCol
                            Behavior on width { NumberAnimation { duration: 60; easing.type: Easing.OutQuad } }
                        }
                    }
                }

                Rectangle {
                    id: calibBtn
                    anchors.right: parent.right
                    anchors.rightMargin: 8
                    anchors.verticalCenter: parent.verticalCenter
                    width: calibTxt.implicitWidth + 16
                    height: 26
                    radius: 13
                    color: islandRoot.isCalibrating
                        ? Qt.rgba(islandRoot.warnCol.r, islandRoot.warnCol.g, islandRoot.warnCol.b, 0.25)
                        : calibMa.containsMouse
                            ? Qt.rgba(islandRoot.accentCol.r, islandRoot.accentCol.g, islandRoot.accentCol.b, 0.30)
                            : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.09)
                    border.width: 1
                    border.color: islandRoot.isCalibrating
                        ? Qt.rgba(islandRoot.warnCol.r, islandRoot.warnCol.g, islandRoot.warnCol.b, 0.55)
                        : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.16)

                    Text {
                        id: calibTxt
                        anchors.centerIn: parent
                        text: islandRoot.isCalibrating ? "Listening..." : "Calibrate 10s"
                        color: islandRoot.fgCol
                        font.pixelSize: 10
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: calibMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        enabled: !islandRoot.isCalibrating
                        onClicked: islandRoot.calibrateMicRequested()
                    }
                }
            }

            // Toggle chips row: Quiet Mode, Sentinel, Lasso
            Row {
                width: parent.width
                spacing: 6

                // Quiet Mode chip
                Rectangle {
                    height: 26
                    width: ccQuietLbl.implicitWidth + 20
                    radius: 13
                    color: islandRoot.isQuiet
                        ? Qt.rgba(islandRoot.warnCol.r, islandRoot.warnCol.g, islandRoot.warnCol.b, 0.24)
                        : ccQuietMa.containsMouse
                            ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.14)
                            : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.07)
                    border.width: 1
                    border.color: islandRoot.isQuiet
                        ? Qt.rgba(islandRoot.warnCol.r, islandRoot.warnCol.g, islandRoot.warnCol.b, 0.55)
                        : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.12)

                    Text {
                        id: ccQuietLbl
                        anchors.centerIn: parent
                        text: islandRoot.isQuiet ? "Quiet: ON" : "Quiet: OFF"
                        color: islandRoot.fgCol
                        font.pixelSize: 10
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: ccQuietMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.toggleQuietRequested()
                    }
                }

                // Sentinel toggle chip
                Rectangle {
                    height: 26
                    width: ccSentLbl.implicitWidth + 20
                    radius: 13
                    color: islandRoot.isSentinelOn
                        ? Qt.rgba(islandRoot.okCol.r, islandRoot.okCol.g, islandRoot.okCol.b, 0.18)
                        : ccSentMa.containsMouse
                            ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.14)
                            : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.07)
                    border.width: 1
                    border.color: islandRoot.isSentinelOn
                        ? Qt.rgba(islandRoot.okCol.r, islandRoot.okCol.g, islandRoot.okCol.b, 0.45)
                        : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.12)

                    Text {
                        id: ccSentLbl
                        anchors.centerIn: parent
                        text: islandRoot.isSentinelOn ? "Sentinel: ON" : "Sentinel: OFF"
                        color: islandRoot.fgCol
                        font.pixelSize: 10
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: ccSentMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.toggleSentinelRequested()
                    }
                }

                // Lasso quick trigger chip
                Rectangle {
                    height: 26
                    width: ccLassoLbl.implicitWidth + 18
                    radius: 13
                    color: ccLassoMa.containsMouse
                        ? Qt.rgba(islandRoot.accentCol.r, islandRoot.accentCol.g, islandRoot.accentCol.b, 0.28)
                        : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.07)
                    border.width: 1
                    border.color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.12)

                    Text {
                        id: ccLassoLbl
                        anchors.centerIn: parent
                        text: "Lasso Region"
                        color: islandRoot.fgCol
                        font.pixelSize: 10
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: ccLassoMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.openLassoRequested()
                    }
                }
            }

            // Active Reminders / Watchers / Downloads list
            Column {
                width: parent.width
                spacing: 4

                Text {
                    text: islandRoot.activeItems.length > 0
                        ? ("Active (" + islandRoot.activeItems.length + ")")
                        : "No active reminders, watchers, or downloads"
                    color: islandRoot.mutedCol
                    font.pixelSize: 10
                    font.weight: Font.Medium
                }

                Repeater {
                    model: islandRoot.activeItems.slice(0, 6)

                    Rectangle {
                        required property var modelData
                        readonly property string iId: String((modelData && modelData.id) || "")
                        readonly property string iKind: String((modelData && modelData.kind) || "item").toLowerCase()
                        readonly property string iTitle: String((modelData && (modelData.title || modelData.text || modelData.label)) || iId)
                        readonly property string iDetail: String((modelData && (modelData.detail || modelData.etaText || modelData.eta_text)) || "")

                        width: ccCol.width
                        height: 26
                        radius: 8
                        color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.05)

                        Row {
                            anchors.left: parent.left
                            anchors.leftMargin: 8
                            anchors.right: itemCancelBtn.left
                            anchors.rightMargin: 6
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: 6

                            Rectangle {
                                width: 5
                                height: 5
                                radius: 2.5
                                anchors.verticalCenter: parent.verticalCenter
                                color: iKind === "reminder"
                                    ? islandRoot.warnCol
                                    : iKind === "download"
                                        ? islandRoot.okCol
                                        : islandRoot.accentCol
                            }

                            Text {
                                width: Math.max(40, parent.width - 11 - (iDetail.length > 0 ? itemDetailTxt.implicitWidth + 8 : 0))
                                anchors.verticalCenter: parent.verticalCenter
                                text: iTitle
                                color: islandRoot.fgCol
                                font.pixelSize: 11
                                elide: Text.ElideRight
                            }

                            Text {
                                id: itemDetailTxt
                                visible: iDetail.length > 0
                                anchors.verticalCenter: parent.verticalCenter
                                text: iDetail
                                color: islandRoot.mutedCol
                                font.family: "monospace"
                                font.pixelSize: 10
                            }
                        }

                        Rectangle {
                            id: itemCancelBtn
                            width: 18
                            height: 18
                            radius: 9
                            anchors.right: parent.right
                            anchors.rightMargin: 5
                            anchors.verticalCenter: parent.verticalCenter
                            color: itemCancelMa.containsMouse
                                ? Qt.rgba(islandRoot.dangerCol.r, islandRoot.dangerCol.g, islandRoot.dangerCol.b, 0.22)
                                : "transparent"

                            Text {
                                anchors.centerIn: parent
                                text: "×"
                                color: itemCancelMa.containsMouse ? islandRoot.dangerCol : islandRoot.mutedCol
                                font.pixelSize: 12
                            }

                            MouseArea {
                                id: itemCancelMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: islandRoot.cancelItemRequested(iKind, iId)
                            }
                        }
                    }
                }
            }

            // Live Service Health LEDs: Strata, Edge, Sentinel, CDP, HUD
            Row {
                width: parent.width
                spacing: 5

                Repeater {
                    model: [
                        { key: "strata", label: "Strata" },
                        { key: "edge", label: "Edge" },
                        { key: "sentinel", label: "Sentinel" },
                        { key: "cdp", label: "CDP" },
                        { key: "hud", label: "HUD" }
                    ]

                    Rectangle {
                        required property var modelData
                        readonly property var svc: (islandRoot.serviceHealth && islandRoot.serviceHealth[modelData.key]) || null
                        height: 22
                        width: Math.floor((ccCol.width - 20) / 5)
                        radius: 11
                        color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.05)
                        border.width: 1
                        border.color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.08)

                        Row {
                            anchors.centerIn: parent
                            spacing: 4

                            Rectangle {
                                width: 6
                                height: 6
                                radius: 3
                                anchors.verticalCenter: parent.verticalCenter
                                color: islandRoot.serviceColor(svc)
                            }

                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: modelData.label
                                color: islandRoot.fgCol
                                font.pixelSize: 10
                                font.weight: Font.Medium
                            }
                        }
                    }
                }
            }
        }
    }

    Rectangle {
        id: pill
        clip: true
        anchors.bottom: parent.bottom
        anchors.horizontalCenter: parent.horizontalCenter
        y: islandRoot.isVisible ? 0 : 12
        opacity: islandRoot.isVisible ? 1.0 : 0.0
        visible: opacity > 0.01

        width: islandRoot.inputOpen
            ? 460
            : Math.max(132, Math.min(540, contentRow.implicitWidth + 28))
        height: islandRoot.inputOpen ? 44 : 38
        radius: height / 2

        // Theme-matched translucent frosted glass surface
        color: islandRoot.isHovered
            ? Qt.rgba(islandRoot.bgCol.r, islandRoot.bgCol.g, islandRoot.bgCol.b, 0.92)
            : Qt.rgba(islandRoot.bgCol.r, islandRoot.bgCol.g, islandRoot.bgCol.b, 0.82)

        border.width: (islandRoot.isListening || islandRoot.isFollowup) ? 1.5 : 1
        border.color: islandRoot.isHalted
            ? Qt.rgba(islandRoot.dangerCol.r, islandRoot.dangerCol.g, islandRoot.dangerCol.b, 0.60)
            : (islandRoot.isFollowup || islandRoot.isListening)
                ? Qt.rgba(islandRoot.accentCol.r, islandRoot.accentCol.g, islandRoot.accentCol.b, 0.34 + 0.36 * islandRoot.breathePulse)
                : islandRoot.inputOpen || islandRoot.controlCenterOpen
                    ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.28)
                    : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.14)

        Behavior on width { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
        Behavior on height { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
        Behavior on radius { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
        Behavior on opacity { NumberAnimation { duration: 170; easing.type: Easing.OutCubic } }
        Behavior on y { NumberAnimation { duration: 200; easing.type: Easing.OutCubic } }
        Behavior on border.color { ColorAnimation { duration: 120 } }

        HoverHandler {
            id: capsuleHover
        }

        // Left click = dismiss, Right click = toggle Control Center Popover
        MouseArea {
            id: bgClickArea
            anchors.fill: parent
            z: 0
            enabled: !islandRoot.inputOpen && islandRoot.isVisible
            acceptedButtons: Qt.LeftButton | Qt.RightButton
            cursorShape: Qt.PointingHandCursor
            onClicked: mouse => {
                if (mouse.button === Qt.RightButton) {
                    islandRoot.toggleControlCenterRequested();
                } else if (islandRoot.controlCenterOpen) {
                    islandRoot.toggleControlCenterRequested();
                } else {
                    islandRoot.dismissRequested();
                }
            }
        }

        // Subtle top glass sheen
        Rectangle {
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.leftMargin: 18
            anchors.rightMargin: 18
            height: 1
            z: 2
            color: (islandRoot.isListening || islandRoot.isFollowup)
                ? Qt.rgba(islandRoot.accentCol.r, islandRoot.accentCol.g, islandRoot.accentCol.b, 0.22 + 0.36 * islandRoot.breathePulse)
                : Qt.rgba(1, 1, 1, 0.09)
        }

        // Breathing listening hairline / countdown along bottom edge
        Rectangle {
            visible: !islandRoot.inputOpen && (islandRoot.isFollowup || islandRoot.isListening)
            anchors.bottom: parent.bottom
            anchors.horizontalCenter: parent.horizontalCenter
            height: 2
            radius: 1
            z: 2
            width: islandRoot.isFollowup && islandRoot.followupRatio > 0.005
                ? Math.max(0, (pill.width - 28) * islandRoot.followupRatio)
                : (islandRoot.isListening ? Math.max(24, (pill.width - 36) * (0.55 + 0.45 * islandRoot.breathePulse)) : 0)
            color: Qt.rgba(
                islandRoot.accentCol.r,
                islandRoot.accentCol.g,
                islandRoot.accentCol.b,
                0.35 + 0.48 * islandRoot.breathePulse
            )
        }

        // Mode A: Normal active capsule row
        Row {
            id: contentRow
            visible: !islandRoot.inputOpen
            anchors.centerIn: parent
            spacing: 9
            z: 1

            // Live 5-bar audio waveform / status indicator
            Row {
                id: waveRow
                spacing: 3
                anchors.verticalCenter: parent.verticalCenter
                visible: !islandRoot.isHalted && !islandRoot.isDone

                Repeater {
                    model: [0.46, 0.82, 1.0, 0.78, 0.44]

                    Rectangle {
                        required property int index
                        required property real modelData

                        width: 3
                        radius: 1.5
                        anchors.verticalCenter: parent.verticalCenter

                        readonly property real rawLvl: Number(islandRoot.islandState.waveform || 0.0)
                        readonly property real dynamicH: {
                            if (islandRoot.isListening) {
                                const wave = 0.5 + 0.5 * Math.sin(islandRoot.phase * 1.4 + index * 0.95);
                                const amp = Math.max(0.14, rawLvl * 0.92 + wave * (0.12 + rawLvl * 0.25));
                                return 4 + amp * 13 * modelData;
                            }
                            if (islandRoot.isFollowup) {
                                const breathe = 0.5 + 0.5 * Math.sin(islandRoot.phase * 0.55 + index * 0.7);
                                return 3.5 + (0.16 * breathe + rawLvl * 0.55) * 10 * modelData;
                            }
                            if (islandRoot.isBusy) {
                                const shimmer = 0.5 + 0.5 * Math.sin(islandRoot.phase * 1.15 - index * 0.65);
                                return 4 + shimmer * 9 * modelData;
                            }
                            if (islandRoot.isSpeaking) {
                                const talk = 0.5 + 0.5 * Math.sin(islandRoot.phase * 1.7 + index * 1.25);
                                return 4.5 + talk * 11 * modelData;
                            }
                            return 4;
                        }

                        height: dynamicH
                        color: islandRoot.isListening
                            ? islandRoot.fgCol
                            : islandRoot.isFollowup
                                ? Qt.rgba(islandRoot.accentCol.r, islandRoot.accentCol.g, islandRoot.accentCol.b, 0.62 + 0.30 * islandRoot.breathePulse)
                                : islandRoot.accentCol

                        Behavior on height { NumberAnimation { duration: 75; easing.type: Easing.OutQuad } }
                    }
                }
            }

            // Minimal dot for done / halted states
            Rectangle {
                visible: islandRoot.isDone || islandRoot.isHalted
                width: 7
                height: 7
                radius: 3.5
                anchors.verticalCenter: parent.verticalCenter
                color: islandRoot.isHalted ? islandRoot.dangerCol : islandRoot.fgCol
                opacity: islandRoot.isHalted ? 0.95 : 0.75
            }

            // Live streaming caption (while listening) or clean human status text
            Text {
                id: statusText
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, islandRoot.showLiveCaption ? 380 : 270)
                elide: islandRoot.showLiveCaption ? Text.ElideLeft : Text.ElideRight
                font.pixelSize: 13
                font.weight: islandRoot.showLiveCaption ? Font.Normal : Font.Medium
                font.letterSpacing: 0.12
                color: islandRoot.isHalted
                    ? islandRoot.dangerCol
                    : islandRoot.isFollowup
                        ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.78)
                        : islandRoot.fgCol
                text: {
                    if (islandRoot.showLiveCaption) return islandRoot.liveCaption;
                    const s = islandRoot.islandState;
                    if (islandRoot.isHalted) return s.text || "Stopped";
                    if (islandRoot.isFollowup) return "Listening";
                    if (s.text && s.text.length > 0) return s.text;
                    if (s.toolName && s.toolName.length > 0) return s.toolName;
                    if (islandRoot.isListening) return "Listening";
                    if (islandRoot.isBusy) return "Thinking";
                    return "Jarvis";
                }
            }

            // Right micro-chips
            Row {
                id: chipsRow
                spacing: 5
                anchors.verticalCenter: parent.verticalCenter

                // Audio / Quiet badge pill
                Rectangle {
                    id: quietChip
                    visible: islandRoot.isQuiet || capsuleHover.hovered
                    width: quietLbl.implicitWidth + 12
                    height: 20
                    radius: 10
                    anchors.verticalCenter: parent.verticalCenter
                    color: islandRoot.isQuiet
                        ? Qt.rgba(islandRoot.accentCol.r, islandRoot.accentCol.g, islandRoot.accentCol.b, 0.24)
                        : quietMa.containsMouse
                            ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.14)
                            : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.08)
                    border.width: 1
                    border.color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, islandRoot.isQuiet ? 0.22 : 0.10)

                    Text {
                        id: quietLbl
                        anchors.centerIn: parent
                        text: islandRoot.isQuiet
                            ? "Quiet"
                            : (islandRoot.audioLabel.length > 0 ? islandRoot.audioLabel : "Audio")
                        color: islandRoot.isQuiet ? islandRoot.fgCol : islandRoot.mutedCol
                        font.pixelSize: 10
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: quietMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.toggleQuietRequested()
                    }
                }

                // Undo mini-button
                Rectangle {
                    id: undoChip
                    visible: islandRoot.canUndo
                    width: undoLbl.implicitWidth + 10
                    height: 20
                    radius: 10
                    anchors.verticalCenter: parent.verticalCenter
                    color: undoMa.containsMouse
                        ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.16)
                        : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.09)
                    border.width: 1
                    border.color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.14)

                    Text {
                        id: undoLbl
                        anchors.centerIn: parent
                        text: (undoMa.containsMouse && islandRoot.statusMeta && islandRoot.statusMeta.undoLabel)
                            ? ("↩ " + String(islandRoot.statusMeta.undoLabel))
                            : "↩"
                        color: undoMa.containsMouse ? islandRoot.fgCol : islandRoot.mutedCol
                        font.pixelSize: 11
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: undoMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.undoRequested()
                    }
                }

                // Shadow workspace count badge
                Rectangle {
                    id: shadowChip
                    visible: islandRoot.effectiveShadowCount > 0
                    width: shadowLbl.implicitWidth + 11
                    height: 20
                    radius: 10
                    anchors.verticalCenter: parent.verticalCenter
                    color: shadowMa.containsMouse
                        ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.16)
                        : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.10)
                    border.width: 1
                    border.color: Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.12)

                    Text {
                        id: shadowLbl
                        anchors.centerIn: parent
                        text: String(islandRoot.effectiveShadowCount)
                        color: shadowMa.containsMouse ? islandRoot.fgCol : islandRoot.mutedCol
                        font.pixelSize: 10
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: shadowMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.peekShadowRequested()
                    }
                }

                // Inline Type trigger chip (⌘)
                Rectangle {
                    id: typeChip
                    width: 22
                    height: 20
                    radius: 10
                    anchors.verticalCenter: parent.verticalCenter
                    color: typeMa.containsMouse
                        ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.16)
                        : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.07)

                    Text {
                        anchors.centerIn: parent
                        text: "⌘"
                        color: typeMa.containsMouse ? islandRoot.fgCol : islandRoot.mutedCol
                        font.pixelSize: 11
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: typeMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.toggleInputRequested()
                    }
                }

                // Control center gear chip
                Rectangle {
                    id: ccChip
                    visible: capsuleHover.hovered || islandRoot.controlCenterOpen
                    width: 20
                    height: 20
                    radius: 10
                    anchors.verticalCenter: parent.verticalCenter
                    color: (islandRoot.controlCenterOpen || ccChipMa.containsMouse)
                        ? Qt.rgba(islandRoot.accentCol.r, islandRoot.accentCol.g, islandRoot.accentCol.b, 0.25)
                        : Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.07)

                    Text {
                        anchors.centerIn: parent
                        text: "≡"
                        color: (islandRoot.controlCenterOpen || ccChipMa.containsMouse) ? islandRoot.fgCol : islandRoot.mutedCol
                        font.pixelSize: 11
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: ccChipMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.toggleControlCenterRequested()
                    }
                }

                // Subtle close × on hover
                Rectangle {
                    id: closeChip
                    visible: capsuleHover.hovered
                    width: 20
                    height: 20
                    radius: 10
                    anchors.verticalCenter: parent.verticalCenter
                    color: closeMa.containsMouse
                        ? Qt.rgba(islandRoot.dangerCol.r, islandRoot.dangerCol.g, islandRoot.dangerCol.b, 0.22)
                        : "transparent"

                    Text {
                        anchors.centerIn: parent
                        text: "×"
                        color: closeMa.containsMouse ? islandRoot.fgCol : islandRoot.mutedCol
                        font.pixelSize: 13
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: closeMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: islandRoot.dismissRequested()
                    }
                }
            }
        }

        // Mode B: Hybrid Inline Input mode (460x44)
        Row {
            id: inputRow
            visible: islandRoot.inputOpen
            anchors.fill: parent
            anchors.leftMargin: 14
            anchors.rightMargin: 10
            spacing: 8
            z: 1

            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: "⌘"
                color: islandRoot.accentCol
                font.pixelSize: 13
                font.weight: Font.Medium
            }

            Item {
                anchors.verticalCenter: parent.verticalCenter
                width: inputRow.width - 78
                height: 28
                clip: true

                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.left: parent.left
                    anchors.right: parent.right
                    visible: textInput.text.length === 0
                    text: "Ask Jarvis or paste..."
                    color: islandRoot.mutedCol
                    font.pixelSize: 13
                    elide: Text.ElideRight
                }

                TextInput {
                    id: textInput
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.left: parent.left
                    anchors.right: parent.right
                    focus: islandRoot.inputOpen
                    selectByMouse: true
                    color: islandRoot.fgCol
                    selectionColor: Qt.rgba(islandRoot.accentCol.r, islandRoot.accentCol.g, islandRoot.accentCol.b, 0.35)
                    selectedTextColor: islandRoot.fgCol
                    font.pixelSize: 13
                    verticalAlignment: TextInput.AlignVCenter

                    onAccepted: {
                        const trimmed = textInput.text.trim();
                        if (trimmed.length > 0) {
                            textInput.text = "";
                            islandRoot.textSubmitted(trimmed);
                        } else {
                            islandRoot.toggleInputRequested();
                        }
                    }

                    Keys.onEscapePressed: {
                        textInput.text = "";
                        islandRoot.toggleInputRequested();
                    }
                }
            }

            // Close input chip (keeps active background jobs intact)
            Rectangle {
                width: 24
                height: 24
                radius: 12
                anchors.verticalCenter: parent.verticalCenter
                color: inputCloseMa.containsMouse
                    ? Qt.rgba(islandRoot.fgCol.r, islandRoot.fgCol.g, islandRoot.fgCol.b, 0.14)
                    : "transparent"

                Text {
                    anchors.centerIn: parent
                    text: "×"
                    color: inputCloseMa.containsMouse ? islandRoot.fgCol : islandRoot.mutedCol
                    font.pixelSize: 14
                    font.weight: Font.Medium
                }

                MouseArea {
                    id: inputCloseMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        textInput.text = "";
                        islandRoot.toggleInputRequested();
                    }
                }
            }
        }
    }
}
