import QtQuick

Item {
    id: siriRoot

    signal dismissRequested()
    signal dismissCardRequested()
    signal actionTriggered(string actionId, string value)
    signal textSubmitted(string text)
    signal toggleInputRequested()
    signal undoRequested()
    signal toggleQuietRequested()
    signal toggleSentinelRequested()
    signal calibrateMicRequested()
    signal openLassoRequested()
    signal toggleControlCenterRequested()
    signal cancelItemRequested(string itemKind, string itemId)
    signal hoverChanged(bool hovered)

    property var islandState: ({
        active: false,
        mode: "idle",
        userText: "",
        text: "",
        toolName: "",
        agyJob: "",
        agyDetail: "",
        shadowCount: 0,
        waveform: 0.0,
        followupMs: 0,
        followupTick: 0,
        actions: []
    })

    property var cardState: ({
        visible: false,
        id: "",
        variant: "info",
        accent: "",
        tier: "actionable",
        source: "",
        requiresConfirm: false,
        timeoutS: 0,
        title: "",
        body: "",
        code: "",
        copyText: "",
        voiceHint: "",
        summaryItems: [],
        progress: -1,
        percent: -1,
        speedMbps: 0,
        etaS: 0,
        etaText: "",
        state: "active",
        actions: []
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
        hud: { ok: true, detail: "" }
    })

    property var activeItems: []
    property bool inputOpen: false
    property bool controlCenterOpen: false
    property string liveCaption: ""
    property bool copiedFlash: false
    property bool _localCopied: false

    // Siri-inspired iridescent palette (not drab monochrome)
    readonly property color glassBg: "#10131a"
    readonly property color fgCol: "#f4f6fb"
    readonly property color subFgCol: "#b8c0d0"
    readonly property color mutedCol: "#7c8598"
    readonly property color siriCyan: "#38bdf8"
    readonly property color siriIndigo: "#6366f1"
    readonly property color siriViolet: "#a855f7"
    readonly property color siriPink: "#ec4899"
    readonly property color okCol: "#34d399"
    readonly property color warnCol: "#f59e0b"
    readonly property color dangerCol: "#f43f5e"

    readonly property bool isCardVisible: Boolean(cardState && cardState.visible)
    readonly property bool isActive: Boolean(islandState && islandState.active)
    readonly property bool isVisible: isActive || isCardVisible || inputOpen || controlCenterOpen

    readonly property string mode: String((islandState && islandState.mode) || "idle")
    readonly property bool isListening: mode === "listening"
    readonly property bool isFollowup: mode === "followup"
    readonly property bool isBusy: mode === "thinking" || mode === "tool" || mode === "agy"
    readonly property bool isSpeaking: mode === "speaking"
    readonly property bool isHalted: mode === "halted"
    readonly property bool isDone: mode === "done"

    readonly property string cardVariant: String((cardState && (cardState.variant || cardState.kind)) || "info").toLowerCase()
    readonly property bool isConfirm: isCardVisible && (cardVariant === "confirm" || Boolean(cardState && cardState.requiresConfirm))
    readonly property bool isAlert: isCardVisible && cardVariant === "alert"
    readonly property bool isProgress: isCardVisible && (cardVariant === "progress" || Number((cardState && cardState.progress) ?? -1) >= 0)
    readonly property bool isAmber: isConfirm || (isCardVisible && String((cardState && cardState.accent) || "").toLowerCase() === "amber")

    readonly property bool isQuiet: Boolean(statusMeta && statusMeta.quietMode)
    readonly property bool isSentinelOn: statusMeta && statusMeta.sentinelEnabled !== undefined ? Boolean(statusMeta.sentinelEnabled) : true
    readonly property bool isCalibrating: Boolean(statusMeta && statusMeta.calibrating)
    readonly property bool showCopied: copiedFlash || _localCopied

    readonly property real micLevel: Math.max(
        0.0,
        Math.min(1.0, Math.max(Number((statusMeta && statusMeta.micLevel) || 0.0), Number((islandState && islandState.waveform) || 0.0)))
    )

    readonly property string headerTitle: {
        if (isConfirm) return String(cardState.title || "Confirm Action");
        if (isCardVisible && cardState.title && String(cardState.title) !== "Jarvis" && String(cardState.title) !== "June") {
            return String(cardState.title);
        }
        if (isListening) return "Listening";
        if (mode === "tool") return String(islandState.toolName || islandState.text || "Working");
        if (mode === "agy") return String(islandState.agyDetail || "Coding");
        if (mode === "thinking") return "Thinking";
        if (isSpeaking) return "June";
        if (isFollowup) return "Listening for follow-up";
        if (isHalted) return "Stopped";
        return "June";
    }

    readonly property string displayUserText: {
        if (isListening && liveCaption.length > 0) return liveCaption;
        if (isCardVisible && !isListening) {
            const src = String((cardState && cardState.source) || "");
            if (src.length > 0 && src !== "voice") return "";
        }
        const u = String((islandState && islandState.userText) || "");
        if (u.length > 0) return u;
        return "";
    }

    readonly property string displayBodyText: {
        if (isCardVisible && cardState.body && String(cardState.body).length > 0) {
            return String(cardState.body);
        }
        if (isSpeaking || isDone) {
            const t = String((islandState && islandState.text) || "");
            if (t.length > 0 && t !== "Done") return t;
        }
        return "";
    }

    readonly property string displayCodeText: isCardVisible ? String(cardState.code || "") : ""
    readonly property var summaryItems: (isCardVisible && Array.isArray(cardState.summaryItems)) ? cardState.summaryItems : []
    readonly property string voiceHintText: {
        if (!isCardVisible) return "";
        const vh = String(cardState.voiceHint || "");
        if (vh.length > 0) return vh;
        return isConfirm ? "Say \"confirm\" or \"cancel\"" : "";
    }

    readonly property real progressValue: {
        if (!isCardVisible || !cardState) return -1;
        if (cardState.progress !== undefined && cardState.progress !== null && Number(cardState.progress) >= 0) {
            return Math.max(0.0, Math.min(1.0, Number(cardState.progress)));
        }
        if (cardState.percent !== undefined && cardState.percent !== null && Number(cardState.percent) >= 0) {
            return Math.max(0.0, Math.min(1.0, Number(cardState.percent) / 100.0));
        }
        return -1;
    }
    readonly property int progressPercent: progressValue >= 0 ? Math.round(progressValue * 100) : 0
    readonly property string etaLabel: {
        if (!isCardVisible || !cardState) return "";
        const raw = String(cardState.etaText || "");
        if (raw.length > 0) return raw;
        const parts = [];
        const spd = Number(cardState.speedMbps || 0);
        if (spd > 0.05) parts.push(spd.toFixed(1) + " MB/s");
        const etaS = Math.round(Number(cardState.etaS || 0));
        if (etaS > 0) {
            if (etaS >= 60) parts.push(Math.ceil(etaS / 60) + "m left");
            else parts.push(etaS + "s left");
        }
        return parts.join(" · ");
    }

    readonly property var mergedActions: {
        if (isCardVisible) {
            const raw = Array.isArray(cardState.actions) ? cardState.actions : [];
            if (raw.length > 0) return raw;
            if (isConfirm) {
                return [
                    { id: "confirm", label: "Confirm", style: "primary" },
                    { id: "cancel", label: "Cancel", style: "danger" }
                ];
            }
        }
        if (islandState && Array.isArray(islandState.actions) && islandState.actions.length > 0) {
            return islandState.actions;
        }
        return [];
    }

    readonly property color rimAccent: {
        if (isHalted || isAlert) return dangerCol;
        if (isAmber) return warnCol;
        if (isListening || isFollowup) return siriCyan;
        if (isBusy) return siriViolet;
        if (isSpeaking) return siriPink;
        return siriIndigo;
    }

    readonly property bool isHovered: panelHover.hovered || inputOpen || controlCenterOpen
    onIsHoveredChanged: siriRoot.hoverChanged(isHovered)

    onInputOpenChanged: {
        if (inputOpen) {
            Qt.callLater(function() {
                if (siriRoot.inputOpen) {
                    inputField.forceActiveFocus();
                }
            });
        } else {
            inputField.focus = false;
        }
    }

    property real phase: 0.0
    property real followupRatio: 0.0
    property int _lastFollowupTick: -1
    readonly property real breathe: 0.5 + 0.5 * Math.sin(phase * 0.85)

    FrameAnimation {
        running: siriRoot.isVisible && (siriRoot.isListening || siriRoot.isFollowup || siriRoot.isBusy || siriRoot.isSpeaking || siriRoot.isConfirm)
        onTriggered: siriRoot.phase += frameTime * 3.8
    }

    NumberAnimation {
        id: followupAnim
        target: siriRoot
        property: "followupRatio"
        from: 1.0
        to: 0.0
        duration: Math.max(500, Number((siriRoot.islandState && siriRoot.islandState.followupMs) || 10000))
        easing.type: Easing.Linear
    }

    onIslandStateChanged: {
        const ms = Number((islandState && islandState.followupMs) || 0);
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

    Timer {
        id: localCopyTimer
        interval: 1200
        repeat: false
        onTriggered: siriRoot._localCopied = false
    }

    function normActionId(item) {
        if (typeof item === "string") return item.toLowerCase();
        if (item && typeof item === "object") return String(item.id || item.action || item.label || "").toLowerCase();
        return "";
    }

    function normActionLabel(item) {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") return String(item.label || item.id || item.action || "");
        return "";
    }

    function normActionStyle(item) {
        if (item && typeof item === "object" && item.style) return String(item.style).toLowerCase();
        const id = normActionId(item);
        if (id === "confirm" || id === "send" || id === "approve") return "primary";
        if (id === "cancel" || id === "revert" || id === "revert_agy" || id === "delete") return "danger";
        return "default";
    }

    function normActionValue(item) {
        if (item && typeof item === "object") {
            if (item.value !== undefined) return String(item.value);
            if (item.url !== undefined) return String(item.url);
            if (item.minutes !== undefined) return String(item.minutes);
            if (item.workspace !== undefined) return String(item.workspace);
            if (item.undo_id !== undefined) return String(item.undo_id);
        }
        if (normActionId(item) === "copy") {
            return displayCodeText.length > 0 ? displayCodeText : displayBodyText;
        }
        return "";
    }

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

    implicitWidth: 396
    implicitHeight: panelFrame.implicitHeight + 8
    width: implicitWidth
    height: implicitHeight

    // Outer iridescent glow halo (macOS Siri rim)
    Rectangle {
        id: glowFrame
        anchors.fill: panelFrame
        anchors.margins: -2
        radius: panelFrame.radius + 2
        opacity: siriRoot.isVisible ? (siriRoot.isListening || siriRoot.isBusy || siriRoot.isSpeaking ? 0.55 + 0.30 * siriRoot.breathe : 0.32) : 0.0
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: siriRoot.isAmber ? siriRoot.warnCol : (siriRoot.isHalted || siriRoot.isAlert ? siriRoot.dangerCol : siriRoot.siriCyan) }
            GradientStop { position: 0.38; color: siriRoot.isAmber ? "#fbbf24" : (siriRoot.isHalted || siriRoot.isAlert ? "#fb7185" : siriRoot.siriIndigo) }
            GradientStop { position: 0.72; color: siriRoot.isAmber ? siriRoot.warnCol : (siriRoot.isHalted || siriRoot.isAlert ? siriRoot.dangerCol : siriRoot.siriViolet) }
            GradientStop { position: 1.0; color: siriRoot.isAmber ? "#f97316" : (siriRoot.isHalted || siriRoot.isAlert ? "#f43f5e" : siriRoot.siriPink) }
        }
        Behavior on opacity { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
    }

    Rectangle {
        id: panelFrame
        anchors.top: parent.top
        anchors.topMargin: 4
        anchors.horizontalCenter: parent.horizontalCenter
        width: 392
        implicitHeight: Math.min(540, mainCol.implicitHeight + 28)
        height: implicitHeight
        radius: 22
        clip: true
        color: panelHover.hovered
            ? Qt.rgba(siriRoot.glassBg.r, siriRoot.glassBg.g, siriRoot.glassBg.b, 0.95)
            : Qt.rgba(siriRoot.glassBg.r, siriRoot.glassBg.g, siriRoot.glassBg.b, 0.90)
        border.width: 1
        border.color: Qt.rgba(1, 1, 1, panelHover.hovered ? 0.20 : 0.13)

        Behavior on height { NumberAnimation { duration: 170; easing.type: Easing.OutCubic } }

        HoverHandler {
            id: panelHover
        }

        // Right-click anywhere on panel to toggle compact Control Center
        MouseArea {
            anchors.fill: parent
            z: 0
            acceptedButtons: Qt.RightButton
            onClicked: siriRoot.toggleControlCenterRequested()
        }

        // Top specular glass highlight
        Rectangle {
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.leftMargin: 20
            anchors.rightMargin: 20
            height: 1
            color: Qt.rgba(1, 1, 1, 0.16)
        }

        // Bottom follow-up countdown / thinking shimmer hairline
        Rectangle {
            visible: siriRoot.isFollowup || siriRoot.isBusy
            anchors.bottom: parent.bottom
            anchors.horizontalCenter: parent.horizontalCenter
            height: 2
            radius: 1
            width: siriRoot.isFollowup
                ? Math.max(0, (panelFrame.width - 36) * siriRoot.followupRatio)
                : Math.max(48, (panelFrame.width - 48) * (0.35 + 0.55 * siriRoot.breathe))
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: siriRoot.siriCyan }
                GradientStop { position: 0.5; color: siriRoot.siriViolet }
                GradientStop { position: 1.0; color: siriRoot.siriPink }
            }
        }

        Column {
            id: mainCol
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.margins: 14
            spacing: 10
            z: 1

            // Header: Siri Iridescent Orb + State/Title + subtle quick icons
            Item {
                width: parent.width
                height: 36

                // Animated organic macOS Siri orb
                Item {
                    id: siriOrb
                    width: 34
                    height: 34
                    anchors.left: parent.left
                    anchors.verticalCenter: parent.verticalCenter

                    readonly property real orbScale: siriRoot.isListening
                        ? (0.94 + siriRoot.micLevel * 0.24)
                        : siriRoot.isSpeaking
                            ? (0.96 + 0.10 * Math.abs(Math.sin(siriRoot.phase * 1.6)))
                            : siriRoot.isBusy
                                ? (0.95 + 0.07 * siriRoot.breathe)
                                : 1.0

                    scale: orbScale
                    Behavior on scale { NumberAnimation { duration: 70; easing.type: Easing.OutQuad } }

                    // Dark base sphere
                    Rectangle {
                        anchors.fill: parent
                        radius: 17
                        color: "#090b12"
                        border.width: 1
                        border.color: Qt.rgba(1, 1, 1, 0.20)
                        clip: true

                        // Lobe 1: Cyan -> Indigo
                        Rectangle {
                            width: 26
                            height: 20
                            radius: 10
                            x: 3 + Math.sin(siriRoot.phase * 1.1) * 4
                            y: 4 + Math.cos(siriRoot.phase * 0.9) * 3
                            rotation: siriRoot.phase * 28
                            opacity: 0.82
                            gradient: Gradient {
                                GradientStop { position: 0.0; color: siriRoot.isAmber ? siriRoot.warnCol : (siriRoot.isHalted ? siriRoot.dangerCol : siriRoot.siriCyan) }
                                GradientStop { position: 1.0; color: siriRoot.isAmber ? "#ea580c" : siriRoot.siriIndigo }
                            }
                        }

                        // Lobe 2: Violet -> Pink
                        Rectangle {
                            width: 24
                            height: 18
                            radius: 9
                            x: 6 - Math.cos(siriRoot.phase * 1.25) * 4
                            y: 10 + Math.sin(siriRoot.phase * 1.05) * 4
                            rotation: -siriRoot.phase * 24
                            opacity: 0.78
                            gradient: Gradient {
                                GradientStop { position: 0.0; color: siriRoot.isAmber ? "#fbbf24" : (siriRoot.isHalted ? "#fb7185" : siriRoot.siriViolet) }
                                GradientStop { position: 1.0; color: siriRoot.isAmber ? "#f97316" : siriRoot.siriPink }
                            }
                        }

                        // Luminous white-cyan inner core
                        Rectangle {
                            width: 12
                            height: 12
                            radius: 6
                            anchors.centerIn: parent
                            opacity: 0.55 + 0.30 * siriRoot.breathe
                            color: siriRoot.isHalted ? "#fecdd3" : (siriRoot.isAmber ? "#fef3c7" : "#e0f2fe")
                        }
                    }
                }

                // Title & subtitle
                Column {
                    anchors.left: siriOrb.right
                    anchors.leftMargin: 11
                    anchors.right: headerControls.left
                    anchors.rightMargin: 8
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 1

                    Text {
                        width: parent.width
                        text: siriRoot.headerTitle
                        color: siriRoot.fgCol
                        font.pixelSize: 14
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                    }

                    Text {
                        visible: siriRoot.isQuiet || (siriRoot.isBusy && siriRoot.mode === "tool")
                        width: parent.width
                        text: siriRoot.isQuiet ? "Quiet mode · visual only" : "Working silently…"
                        color: siriRoot.mutedCol
                        font.pixelSize: 11
                        elide: Text.ElideRight
                    }
                }

                // Minimal header actions: Keyboard input toggle, Control Center dot, Dismiss ×
                Row {
                    id: headerControls
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 4

                    Rectangle {
                        width: 24
                        height: 24
                        radius: 12
                        color: kbMa.containsMouse || siriRoot.inputOpen ? Qt.rgba(1, 1, 1, 0.14) : "transparent"
                        Text {
                            anchors.centerIn: parent
                            text: "⌘"
                            color: siriRoot.inputOpen ? siriRoot.siriCyan : (kbMa.containsMouse ? siriRoot.fgCol : siriRoot.mutedCol)
                            font.pixelSize: 12
                        }
                        MouseArea {
                            id: kbMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: siriRoot.toggleInputRequested()
                        }
                    }

                    Rectangle {
                        width: 24
                        height: 24
                        radius: 12
                        color: closeMa.containsMouse ? Qt.rgba(1, 1, 1, 0.14) : "transparent"
                        Text {
                            anchors.centerIn: parent
                            text: "×"
                            color: closeMa.containsMouse ? siriRoot.fgCol : siriRoot.mutedCol
                            font.pixelSize: 15
                        }
                        MouseArea {
                            id: closeMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (siriRoot.isCardVisible) siriRoot.dismissCardRequested();
                                siriRoot.dismissRequested();
                            }
                        }
                    }
                }
            }

            // User live transcript / spoken query
            Text {
                visible: siriRoot.displayUserText.length > 0 && !siriRoot.inputOpen
                width: parent.width
                text: siriRoot.isListening ? siriRoot.displayUserText : ("“" + siriRoot.displayUserText + "”")
                color: siriRoot.isListening ? siriRoot.fgCol : siriRoot.subFgCol
                font.pixelSize: siriRoot.isListening ? 14 : 12
                font.weight: siriRoot.isListening ? Font.Medium : Font.Normal
                wrapMode: Text.Wrap
                maximumLineCount: 3
                elide: Text.ElideRight
            }

            // June's reply or card body
            Text {
                visible: siriRoot.displayBodyText.length > 0
                width: parent.width
                text: siriRoot.displayBodyText
                color: siriRoot.fgCol
                font.pixelSize: 14
                lineHeight: 1.38
                wrapMode: Text.Wrap
                maximumLineCount: 10
                elide: Text.ElideRight
            }

            // Optional briefing bullets
            Column {
                visible: siriRoot.summaryItems.length > 0
                width: parent.width
                spacing: 5

                Repeater {
                    model: siriRoot.summaryItems.slice(0, 5)
                    Row {
                        required property var modelData
                        width: mainCol.width
                        spacing: 8
                        Rectangle {
                            width: 5
                            height: 5
                            radius: 2.5
                            y: 6
                            color: siriRoot.rimAccent
                        }
                        Text {
                            width: parent.width - 13
                            text: typeof modelData === "string"
                                ? modelData
                                : String((modelData && (modelData.text || modelData.title || modelData.label)) || "")
                            color: siriRoot.subFgCol
                            font.pixelSize: 13
                            wrapMode: Text.Wrap
                            maximumLineCount: 2
                            elide: Text.ElideRight
                        }
                    }
                }
            }

            // Optional progress bar
            Column {
                visible: siriRoot.isProgress && siriRoot.progressValue >= 0
                width: parent.width
                spacing: 5

                Item {
                    width: parent.width
                    height: 15
                    Text {
                        anchors.left: parent.left
                        text: siriRoot.progressPercent + "%"
                        color: siriRoot.siriCyan
                        font.family: "monospace"
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }
                    Text {
                        visible: siriRoot.etaLabel.length > 0
                        anchors.right: parent.right
                        text: siriRoot.etaLabel
                        color: siriRoot.mutedCol
                        font.pixelSize: 11
                    }
                }

                Rectangle {
                    id: progTrack
                    width: parent.width
                    height: 5
                    radius: 2.5
                    clip: true
                    color: Qt.rgba(1, 1, 1, 0.12)
                    Rectangle {
                        height: parent.height
                        radius: 2.5
                        width: Math.max(0, progTrack.width * siriRoot.progressValue)
                        color: siriRoot.rimAccent
                        Behavior on width { NumberAnimation { duration: 200; easing.type: Easing.OutCubic } }
                    }
                }
            }

            // Optional code snippet box
            Rectangle {
                visible: siriRoot.displayCodeText.length > 0
                width: parent.width
                height: codeTextItem.implicitHeight + 16
                radius: 12
                color: Qt.rgba(0.03, 0.04, 0.06, 0.72)
                border.width: 1
                border.color: Qt.rgba(1, 1, 1, 0.10)

                Text {
                    id: codeTextItem
                    anchors.fill: parent
                    anchors.margins: 8
                    text: siriRoot.displayCodeText
                    color: "#e2e8f0"
                    font.family: "monospace"
                    font.pixelSize: 12
                    lineHeight: 1.3
                    wrapMode: Text.WrapAnywhere
                    maximumLineCount: 7
                    elide: Text.ElideRight
                }
            }

            // Inline action chips (Copy, Undo, Confirm, Cancel, Open, etc.)
            Flow {
                visible: siriRoot.mergedActions.length > 0
                width: parent.width
                spacing: 6

                Repeater {
                    model: siriRoot.mergedActions

                    Rectangle {
                        required property var modelData
                        readonly property string actId: siriRoot.normActionId(modelData)
                        readonly property string actLabel: siriRoot.normActionLabel(modelData)
                        readonly property string actValue: siriRoot.normActionValue(modelData)
                        readonly property string actStyle: siriRoot.normActionStyle(modelData)
                        readonly property bool isCopy: actId === "copy"
                        readonly property bool isPrimary: actStyle === "primary"
                        readonly property bool isDanger: actStyle === "danger" || actId === "cancel" || actId === "revert"

                        height: 28
                        width: actLbl.implicitWidth + 22
                        radius: 14
                        color: (isCopy && siriRoot.showCopied)
                            ? Qt.rgba(siriRoot.okCol.r, siriRoot.okCol.g, siriRoot.okCol.b, 0.28)
                            : isPrimary
                                ? Qt.rgba(siriRoot.rimAccent.r, siriRoot.rimAccent.g, siriRoot.rimAccent.b, actMa.containsMouse ? 0.42 : 0.28)
                                : actMa.containsMouse
                                    ? (isDanger
                                        ? Qt.rgba(siriRoot.dangerCol.r, siriRoot.dangerCol.g, siriRoot.dangerCol.b, 0.26)
                                        : Qt.rgba(1, 1, 1, 0.16))
                                    : Qt.rgba(1, 1, 1, 0.08)
                        border.width: 1
                        border.color: isPrimary
                            ? Qt.rgba(siriRoot.rimAccent.r, siriRoot.rimAccent.g, siriRoot.rimAccent.b, 0.65)
                            : Qt.rgba(1, 1, 1, actMa.containsMouse ? 0.26 : 0.12)

                        Text {
                            id: actLbl
                            anchors.centerIn: parent
                            text: (isCopy && siriRoot.showCopied) ? "Copied ✓" : actLabel
                            color: (isDanger && actMa.containsMouse) ? siriRoot.dangerCol : siriRoot.fgCol
                            font.pixelSize: 12
                            font.weight: isPrimary ? Font.DemiBold : Font.Medium
                        }

                        MouseArea {
                            id: actMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (isCopy) {
                                    siriRoot._localCopied = true;
                                    localCopyTimer.restart();
                                }
                                siriRoot.actionTriggered(actId, actValue);
                            }
                        }
                    }
                }
            }

            // Voice confirm hint
            Text {
                visible: siriRoot.voiceHintText.length > 0
                width: parent.width
                text: siriRoot.voiceHintText
                color: siriRoot.mutedCol
                font.pixelSize: 11
                elide: Text.ElideRight
            }

            // Inline text command input (SUPER+ALT+J or keyboard button)
            Rectangle {
                visible: siriRoot.inputOpen
                width: parent.width
                height: 38
                radius: 12
                color: Qt.rgba(1, 1, 1, 0.07)
                border.width: 1
                border.color: Qt.rgba(siriRoot.siriCyan.r, siriRoot.siriCyan.g, siriRoot.siriCyan.b, 0.45)

                TextInput {
                    id: inputField
                    anchors.fill: parent
                    anchors.leftMargin: 12
                    anchors.rightMargin: 12
                    verticalAlignment: TextInput.AlignVCenter
                    color: siriRoot.fgCol
                    font.pixelSize: 13
                    selectByMouse: true
                    clip: true

                    Text {
                        anchors.fill: parent
                        verticalAlignment: Text.AlignVCenter
                        text: "Ask June or paste..."
                        color: siriRoot.mutedCol
                        font.pixelSize: 13
                        visible: inputField.text.length === 0
                    }

                    Keys.onReturnPressed: {
                        const q = inputField.text.trim();
                        inputField.text = "";
                        if (q.length > 0) {
                            siriRoot.textSubmitted(q);
                        } else {
                            siriRoot.toggleInputRequested();
                        }
                    }
                    Keys.onEscapePressed: {
                        inputField.text = "";
                        siriRoot.toggleInputRequested();
                    }
                }
            }

            // Compact inline Control Center drawer (right-click or hotkey)
            Column {
                visible: siriRoot.controlCenterOpen
                width: parent.width
                spacing: 8

                Rectangle {
                    width: parent.width
                    height: 1
                    color: Qt.rgba(1, 1, 1, 0.10)
                }

                Flow {
                    width: parent.width
                    spacing: 6

                    Rectangle {
                        height: 26
                        width: qLbl.implicitWidth + 18
                        radius: 13
                        color: siriRoot.isQuiet
                            ? Qt.rgba(siriRoot.warnCol.r, siriRoot.warnCol.g, siriRoot.warnCol.b, 0.25)
                            : Qt.rgba(1, 1, 1, 0.08)
                        border.width: 1
                        border.color: siriRoot.isQuiet ? siriRoot.warnCol : Qt.rgba(1, 1, 1, 0.12)
                        Text {
                            id: qLbl
                            anchors.centerIn: parent
                            text: siriRoot.isQuiet ? "Quiet: ON" : "Quiet: OFF"
                            color: siriRoot.fgCol
                            font.pixelSize: 11
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: siriRoot.toggleQuietRequested()
                        }
                    }

                    Rectangle {
                        height: 26
                        width: sLbl.implicitWidth + 18
                        radius: 13
                        color: siriRoot.isSentinelOn
                            ? Qt.rgba(siriRoot.okCol.r, siriRoot.okCol.g, siriRoot.okCol.b, 0.20)
                            : Qt.rgba(1, 1, 1, 0.08)
                        border.width: 1
                        border.color: siriRoot.isSentinelOn ? siriRoot.okCol : Qt.rgba(1, 1, 1, 0.12)
                        Text {
                            id: sLbl
                            anchors.centerIn: parent
                            text: siriRoot.isSentinelOn ? "Sentinel: ON" : "Sentinel: OFF"
                            color: siriRoot.fgCol
                            font.pixelSize: 11
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: siriRoot.toggleSentinelRequested()
                        }
                    }

                    Rectangle {
                        height: 26
                        width: lLbl.implicitWidth + 18
                        radius: 13
                        color: Qt.rgba(1, 1, 1, 0.08)
                        border.width: 1
                        border.color: Qt.rgba(1, 1, 1, 0.12)
                        Text {
                            id: lLbl
                            anchors.centerIn: parent
                            text: "Lasso Screen"
                            color: siriRoot.fgCol
                            font.pixelSize: 11
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: siriRoot.openLassoRequested()
                        }
                    }
                }

                // Active Kanban / Watchers / Reminders compact list
                Repeater {
                    model: siriRoot.activeItems.slice(0, 4)
                    Rectangle {
                        required property var modelData
                        width: mainCol.width
                        height: 26
                        radius: 8
                        color: Qt.rgba(1, 1, 1, 0.05)

                        Text {
                            anchors.left: parent.left
                            anchors.leftMargin: 8
                            anchors.right: itemX.left
                            anchors.rightMargin: 6
                            anchors.verticalCenter: parent.verticalCenter
                            text: String((modelData && (modelData.title || modelData.text)) || "Task")
                            color: siriRoot.subFgCol
                            font.pixelSize: 11
                            elide: Text.ElideRight
                        }

                        Text {
                            id: itemX
                            anchors.right: parent.right
                            anchors.rightMargin: 8
                            anchors.verticalCenter: parent.verticalCenter
                            text: "×"
                            color: siriRoot.mutedCol
                            font.pixelSize: 13
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: siriRoot.cancelItemRequested(
                                    String((modelData && modelData.kind) || "job"),
                                    String((modelData && modelData.id) || "")
                                )
                            }
                        }
                    }
                }

                // Service Health LEDs
                Row {
                    width: parent.width
                    spacing: 6
                    Repeater {
                        model: [
                            { key: "strata", label: "Strata" },
                            { key: "edge", label: "Edge" },
                            { key: "sentinel", label: "Sentinel" },
                            { key: "hud", label: "HUD" }
                        ]
                        Rectangle {
                            required property var modelData
                            readonly property var svc: (siriRoot.serviceHealth && siriRoot.serviceHealth[modelData.key]) || null
                            height: 22
                            width: Math.floor((mainCol.width - 18) / 4)
                            radius: 11
                            color: Qt.rgba(1, 1, 1, 0.05)
                            Row {
                                anchors.centerIn: parent
                                spacing: 5
                                Rectangle {
                                    width: 6
                                    height: 6
                                    radius: 3
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: siriRoot.serviceColor(svc)
                                }
                                Text {
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: modelData.label
                                    color: siriRoot.subFgCol
                                    font.pixelSize: 10
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
