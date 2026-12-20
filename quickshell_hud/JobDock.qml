import QtQuick

Item {
    id: dockRoot

    signal actionTriggered(string actionId, string value)
    signal jobDismissed(string jobId)
    signal summonShadow(string query)
    signal closeShadow(string query)
    signal peekShadow()
    signal shadowPipActiveChanged(bool active)
    signal hoverChanged(bool hovered)

    property var jobs: []
    property var shadowWindows: []
    property string shadowPipPath: "/dev/shm/jarvis_shadow_pip.jpg"
    property bool shadowPipAvailable: false
    property int shadowPipTick: 0
    property bool shadowPipPinned: false
    property var themeColors: ({
        bg: "#101315",
        fg: "#cacccc",
        muted: "#6e747a",
        accent: "#798186",
        danger: "#de6145"
    })

    property bool shadowDrawerOpen: false
    property int _localPipTick: 0

    readonly property alias hitTarget: dockHitBox
    readonly property int jobCount: Array.isArray(jobs) ? jobs.length : 0
    readonly property int shadowCount: Array.isArray(shadowWindows) ? shadowWindows.length : 0
    readonly property bool hasContent: jobCount > 0 || shadowCount > 0
    readonly property bool pipVisible: shadowCount > 0 && (shadowDrawerOpen || shadowPipPinned)
    readonly property string primaryShadowQuery: {
        if (!Array.isArray(shadowWindows) || shadowWindows.length === 0) return "";
        const w = shadowWindows[0];
        return String((w && (w.address || w.title || w["class"])) || "");
    }
    readonly property string primaryShadowTitle: {
        if (!Array.isArray(shadowWindows) || shadowWindows.length === 0) return "special:jarvis";
        const w = shadowWindows[0];
        return String((w && (w.title || w["class"] || w.address)) || "special:jarvis");
    }

    readonly property color bgCol: Qt.color(themeColors.bg || "#101315")
    readonly property color fgCol: Qt.color(themeColors.fg || "#cacccc")
    readonly property color mutedCol: Qt.color(themeColors.muted || "#6e747a")
    readonly property color accentCol: Qt.color(themeColors.accent || "#798186")
    readonly property color dangerCol: Qt.color(themeColors.danger || "#de6145")

    onShadowCountChanged: {
        if (shadowCount === 0) {
            shadowDrawerOpen = false;
            shadowPipPinned = false;
        }
    }

    onPipVisibleChanged: {
        dockRoot.shadowPipActiveChanged(pipVisible);
        if (pipVisible) {
            dockRoot._localPipTick += 1;
            dockRoot.peekShadow();
        }
    }

    function jobStatus(job) {
        return String((job && job.status) || "running").toLowerCase();
    }

    function jobProgress(job) {
        if (!job) return -1;
        if (job.progress !== undefined && job.progress !== null && Number(job.progress) >= 0) {
            return Math.max(0.0, Math.min(1.0, Number(job.progress)));
        }
        if (job.percent !== undefined && job.percent !== null && Number(job.percent) >= 0) {
            return Math.max(0.0, Math.min(1.0, Number(job.percent) / 100.0));
        }
        return -1;
    }

    function jobLabel(job) {
        if (!job) return "";
        const kind = String(job.kind || "").toLowerCase();
        const title = String(job.title || (kind === "agy" ? "agy" : kind === "june" ? "June" : kind === "watcher" ? "Watch" : kind === "download" ? "Download" : "Job"));
        let detail = String(job.detail || job.eta_text || job.etaText || "");
        if (!detail) {
            const p = jobProgress(job);
            if (p >= 0) {
                detail = Math.round(p * 100) + "%";
            } else {
                let fileCount = 0;
                if (typeof job.files === "number" && job.files > 0) {
                    fileCount = Math.floor(job.files);
                } else if (Array.isArray(job.files) && job.files.length > 0) {
                    fileCount = job.files.length;
                }
                if (fileCount > 0) {
                    detail = fileCount + (fileCount === 1 ? " file" : " files");
                }
            }
        }
        return detail.length > 0 ? (title + " · " + detail) : title;
    }

    function jobActions(job) {
        if (job && Array.isArray(job.actions) && job.actions.length > 0) {
            return job.actions;
        }
        const kind = String((job && job.kind) || "").toLowerCase();
        const st = jobStatus(job);
        if (kind === "agy" && (st === "done" || st === "completed" || st === "ready")) {
            return [{ id: "revert", label: "Revert", value: String(job.job_id || "") }];
        }
        if (kind === "watcher" && st === "running") {
            return [{ id: "cancel", label: "Cancel", value: String(job.job_id || "") }];
        }
        return [];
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

    function normActionValue(item, job) {
        if (item && typeof item === "object" && item.value !== undefined) return String(item.value);
        return String((job && job.job_id) || "");
    }

    // 2 fps live thumbnail reload ONLY while Shadow PiP is visible
    Timer {
        id: pipRefreshTimer
        interval: 500
        repeat: true
        running: dockRoot.pipVisible
        onTriggered: {
            dockRoot._localPipTick += 1;
        }
    }

    // Debounced auto-close on hover leave so moving cursor from pill -> PiP stays smooth
    Timer {
        id: pipCloseTimer
        interval: 280
        repeat: false
        onTriggered: {
            if (!dockRoot.shadowPipPinned && !shadowHover.hovered && !pipHover.hovered) {
                dockRoot.shadowDrawerOpen = false;
            }
        }
    }

    implicitWidth: dockRoot.hasContent ? dockCol.implicitWidth : 0
    implicitHeight: dockRoot.hasContent ? dockCol.implicitHeight : 0
    width: implicitWidth
    height: implicitHeight
    visible: dockCol.opacity > 0.01

    Item {
        id: dockHitBox
        anchors.centerIn: dockCol
        width: dockRoot.hasContent ? dockCol.width : 0
        height: dockRoot.hasContent ? dockCol.height : 0
    }

    HoverHandler {
        id: dockHover
        onHoveredChanged: dockRoot.hoverChanged(hovered)
    }

    Column {
        id: dockCol
        anchors.horizontalCenter: parent.horizontalCenter
        spacing: 6
        opacity: dockRoot.hasContent ? 1.0 : 0.0
        Behavior on opacity { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }

        // Live 2 fps Shadow Workspace PiP mini-monitor / hover drawer
        Rectangle {
            id: shadowDrawer
            visible: dockRoot.pipVisible
            anchors.horizontalCenter: parent.horizontalCenter
            width: 360
            height: shadowListCol.implicitHeight + 18
            radius: 14
            clip: true
            color: Qt.rgba(dockRoot.bgCol.r, dockRoot.bgCol.g, dockRoot.bgCol.b, 0.94)
            border.width: 1
            border.color: dockRoot.shadowPipPinned
                ? Qt.rgba(dockRoot.accentCol.r, dockRoot.accentCol.g, dockRoot.accentCol.b, 0.55)
                : Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.18)

            HoverHandler {
                id: pipHover
                onHoveredChanged: {
                    if (hovered) {
                        pipCloseTimer.stop();
                    } else if (!dockRoot.shadowPipPinned && !shadowHover.hovered) {
                        pipCloseTimer.restart();
                    }
                }
            }

            Column {
                id: shadowListCol
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.margins: 9
                spacing: 7

                // PiP header bar: title + live dot + Pin + Summon + Close
                Item {
                    width: parent.width
                    height: 22

                    Row {
                        anchors.left: parent.left
                        anchors.right: pipHeaderActions.left
                        anchors.rightMargin: 6
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 6

                        Rectangle {
                            width: 6
                            height: 6
                            radius: 3
                            anchors.verticalCenter: parent.verticalCenter
                            color: dockRoot.shadowPipAvailable ? "#34d399" : dockRoot.accentCol
                        }

                        Text {
                            width: parent.width - 12
                            anchors.verticalCenter: parent.verticalCenter
                            text: dockRoot.primaryShadowTitle
                            color: dockRoot.fgCol
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                        }
                    }

                    Row {
                        id: pipHeaderActions
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 4

                        // Pin toggle chip
                        Rectangle {
                            width: pinLbl.implicitWidth + 10
                            height: 18
                            radius: 9
                            color: dockRoot.shadowPipPinned
                                ? Qt.rgba(dockRoot.accentCol.r, dockRoot.accentCol.g, dockRoot.accentCol.b, 0.30)
                                : pinMa.containsMouse
                                    ? Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.14)
                                    : Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.07)
                            Text {
                                id: pinLbl
                                anchors.centerIn: parent
                                text: dockRoot.shadowPipPinned ? "Pinned" : "Pin"
                                color: dockRoot.shadowPipPinned ? dockRoot.fgCol : dockRoot.mutedCol
                                font.pixelSize: 10
                                font.weight: Font.Medium
                            }
                            MouseArea {
                                id: pinMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    dockRoot.shadowPipPinned = !dockRoot.shadowPipPinned;
                                }
                            }
                        }

                        // Primary 1-click Summon
                        Rectangle {
                            width: hdrSummonLbl.implicitWidth + 12
                            height: 18
                            radius: 9
                            color: hdrSummonMa.containsMouse
                                ? Qt.rgba(dockRoot.accentCol.r, dockRoot.accentCol.g, dockRoot.accentCol.b, 0.38)
                                : Qt.rgba(dockRoot.accentCol.r, dockRoot.accentCol.g, dockRoot.accentCol.b, 0.22)
                            border.width: 1
                            border.color: Qt.rgba(dockRoot.accentCol.r, dockRoot.accentCol.g, dockRoot.accentCol.b, 0.45)
                            Text {
                                id: hdrSummonLbl
                                anchors.centerIn: parent
                                text: "Summon"
                                color: dockRoot.fgCol
                                font.pixelSize: 10
                                font.weight: Font.DemiBold
                            }
                            MouseArea {
                                id: hdrSummonMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    dockRoot.shadowDrawerOpen = false;
                                    dockRoot.shadowPipPinned = false;
                                    dockRoot.summonShadow(dockRoot.primaryShadowQuery);
                                }
                            }
                        }

                        // 1-click Close
                        Rectangle {
                            width: hdrCloseLbl.implicitWidth + 10
                            height: 18
                            radius: 9
                            color: hdrCloseMa.containsMouse
                                ? Qt.rgba(dockRoot.dangerCol.r, dockRoot.dangerCol.g, dockRoot.dangerCol.b, 0.26)
                                : Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.08)
                            Text {
                                id: hdrCloseLbl
                                anchors.centerIn: parent
                                text: "Close"
                                color: hdrCloseMa.containsMouse ? dockRoot.dangerCol : dockRoot.mutedCol
                                font.pixelSize: 10
                                font.weight: Font.Medium
                            }
                            MouseArea {
                                id: hdrCloseMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    dockRoot.closeShadow(dockRoot.primaryShadowQuery);
                                }
                            }
                        }
                    }
                }

                // Live 2 fps preview frame container
                Rectangle {
                    visible: dockRoot.shadowPipAvailable
                    width: parent.width
                    height: 180
                    radius: 8
                    clip: true
                    color: Qt.rgba(0, 0, 0, 0.45)
                    border.width: 1
                    border.color: Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.12)

                    Image {
                        id: pipPreviewImg
                        anchors.fill: parent
                        fillMode: Image.PreserveAspectCrop
                        cache: false
                        asynchronous: true
                        source: (dockRoot.pipVisible && dockRoot.shadowPipAvailable && dockRoot.shadowPipPath.length > 0)
                            ? ("file://" + dockRoot.shadowPipPath + "?t=" + (dockRoot.shadowPipTick + dockRoot._localPipTick))
                            : ""
                    }

                    // Subtle 2 fps badge
                    Rectangle {
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.margins: 6
                        width: fpsLbl.implicitWidth + 10
                        height: 16
                        radius: 8
                        color: Qt.rgba(0, 0, 0, 0.62)
                        Text {
                            id: fpsLbl
                            anchors.centerIn: parent
                            text: "2 fps"
                            color: dockRoot.fgCol
                            font.family: "monospace"
                            font.pixelSize: 9
                        }
                    }
                }

                // Window list rows (always shown when >1 window or when no live frame yet)
                Column {
                    visible: !dockRoot.shadowPipAvailable || dockRoot.shadowCount > 1
                    width: parent.width
                    spacing: 4

                    Repeater {
                        model: dockRoot.shadowWindows

                        Item {
                            required property var modelData
                            readonly property string winTitle: String((modelData && (modelData.title || modelData["class"] || modelData.address)) || "Hidden Window")
                            readonly property string winQuery: String((modelData && (modelData.address || modelData.title || modelData["class"])) || "")

                            width: shadowListCol.width
                            height: 22

                            Row {
                                anchors.left: parent.left
                                anchors.right: rowBtns.left
                                anchors.rightMargin: 8
                                anchors.verticalCenter: parent.verticalCenter
                                Text {
                                    width: parent.width
                                    text: winTitle
                                    color: Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.86)
                                    font.pixelSize: 11
                                    elide: Text.ElideRight
                                }
                            }

                            Row {
                                id: rowBtns
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                spacing: 4

                                Rectangle {
                                    width: summonLbl.implicitWidth + 12
                                    height: 18
                                    radius: 9
                                    color: summonMa.containsMouse
                                        ? Qt.rgba(dockRoot.accentCol.r, dockRoot.accentCol.g, dockRoot.accentCol.b, 0.30)
                                        : Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.10)
                                    border.width: 1
                                    border.color: Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.16)

                                    Text {
                                        id: summonLbl
                                        anchors.centerIn: parent
                                        text: "Summon"
                                        color: dockRoot.fgCol
                                        font.pixelSize: 10
                                        font.weight: Font.Medium
                                    }

                                    MouseArea {
                                        id: summonMa
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            dockRoot.shadowDrawerOpen = false;
                                            dockRoot.summonShadow(winQuery);
                                        }
                                    }
                                }

                                Rectangle {
                                    width: 18
                                    height: 18
                                    radius: 9
                                    color: closeWinMa.containsMouse
                                        ? Qt.rgba(dockRoot.dangerCol.r, dockRoot.dangerCol.g, dockRoot.dangerCol.b, 0.25)
                                        : "transparent"
                                    Text {
                                        anchors.centerIn: parent
                                        text: "×"
                                        color: closeWinMa.containsMouse ? dockRoot.dangerCol : dockRoot.mutedCol
                                        font.pixelSize: 12
                                    }
                                    MouseArea {
                                        id: closeWinMa
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: dockRoot.closeShadow(winQuery)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compact horizontal wrap/row of frosted job & shadow pills
        Flow {
            id: pillsFlow
            anchors.horizontalCenter: parent.horizontalCenter
            width: Math.min(540, implicitWidth)
            spacing: 6

            Repeater {
                model: dockRoot.jobs

                Rectangle {
                    id: jobPill
                    required property var modelData
                    readonly property string jId: String((modelData && modelData.job_id) || "")
                    readonly property string jStatus: dockRoot.jobStatus(modelData)
                    readonly property real jProgress: dockRoot.jobProgress(modelData)
                    readonly property bool isRunning: jStatus === "running" || jStatus === "active"
                    readonly property bool isFailed: jStatus === "failed" || jStatus === "error"
                    readonly property bool isMuted: jStatus === "cancelled" || jStatus === "reverted"
                    readonly property bool isDone: jStatus === "done" || jStatus === "completed" || jStatus === "ready"
                    readonly property var actions: dockRoot.jobActions(modelData)

                    height: 28
                    width: jobRow.implicitWidth + 18
                    radius: 14
                    clip: true
                    color: jobHover.hovered
                        ? Qt.rgba(dockRoot.bgCol.r, dockRoot.bgCol.g, dockRoot.bgCol.b, 0.90)
                        : Qt.rgba(dockRoot.bgCol.r, dockRoot.bgCol.g, dockRoot.bgCol.b, 0.80)
                    border.width: 1
                    border.color: isFailed
                        ? Qt.rgba(dockRoot.dangerCol.r, dockRoot.dangerCol.g, dockRoot.dangerCol.b, 0.42)
                        : Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, jobHover.hovered ? 0.22 : 0.13)

                    HoverHandler {
                        id: jobHover
                    }

                    // Smooth bottom hairline progress bar when progress 0..1 is provided
                    Rectangle {
                        visible: jobPill.jProgress >= 0
                        anchors.bottom: parent.bottom
                        anchors.left: parent.left
                        height: 2
                        width: Math.max(0, jobPill.width * jobPill.jProgress)
                        color: jobPill.isDone ? "#34d399" : (jobPill.isFailed ? dockRoot.dangerCol : dockRoot.accentCol)
                        Behavior on width { NumberAnimation { duration: 220; easing.type: Easing.OutCubic } }
                    }

                    Row {
                        id: jobRow
                        anchors.centerIn: parent
                        spacing: 7

                        // Status dot (animated pulse when running)
                        Rectangle {
                            width: 6
                            height: 6
                            radius: 3
                            anchors.verticalCenter: parent.verticalCenter
                            color: jobPill.isFailed
                                ? dockRoot.dangerCol
                                : jobPill.isMuted
                                    ? dockRoot.mutedCol
                                    : jobPill.isDone
                                        ? "#34d399"
                                        : jobPill.isRunning
                                            ? dockRoot.fgCol
                                            : dockRoot.mutedCol
                            opacity: 0.9

                            SequentialAnimation on opacity {
                                running: jobPill.isRunning
                                loops: Animation.Infinite
                                NumberAnimation { from: 0.35; to: 1.0; duration: 650; easing.type: Easing.InOutSine }
                                NumberAnimation { from: 1.0; to: 0.35; duration: 650; easing.type: Easing.InOutSine }
                            }
                        }

                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: dockRoot.jobLabel(jobPill.modelData)
                            color: dockRoot.fgCol
                            font.pixelSize: 12
                            font.weight: Font.Medium
                            elide: Text.ElideRight
                            width: Math.min(implicitWidth, 230)
                        }

                        // Inline micro action buttons (Revert, Cancel, etc.)
                        Repeater {
                            model: jobPill.actions

                            Rectangle {
                                required property var modelData
                                readonly property string aId: dockRoot.normActionId(modelData)
                                readonly property string aLbl: dockRoot.normActionLabel(modelData)
                                readonly property string aVal: dockRoot.normActionValue(modelData, jobPill.modelData)

                                anchors.verticalCenter: parent.verticalCenter
                                width: actTxt.implicitWidth + 10
                                height: 18
                                radius: 9
                                color: actMa.containsMouse
                                    ? Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.16)
                                    : Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.08)

                                Text {
                                    id: actTxt
                                    anchors.centerIn: parent
                                    text: aLbl
                                    color: (aId === "revert" || aId === "revert_agy" || aId === "cancel" || aId === "cancel_watcher") && actMa.containsMouse
                                        ? dockRoot.dangerCol
                                        : dockRoot.fgCol
                                    font.pixelSize: 10
                                    font.weight: Font.Medium
                                }

                                MouseArea {
                                    id: actMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: dockRoot.actionTriggered(aId, aVal)
                                }
                            }
                        }

                        // Dismiss job ×
                        Rectangle {
                            anchors.verticalCenter: parent.verticalCenter
                            width: 16
                            height: 16
                            radius: 8
                            color: xMa.containsMouse
                                ? Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.15)
                                : "transparent"

                            Text {
                                anchors.centerIn: parent
                                text: "×"
                                color: xMa.containsMouse ? dockRoot.fgCol : dockRoot.mutedCol
                                font.pixelSize: 12
                            }

                            MouseArea {
                                id: xMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: dockRoot.jobDismissed(jobPill.jId)
                            }
                        }
                    }
                }
            }

            // Sleek Shadow (N) chip (hover opens live 2 fps PiP, click toggles pin/drawer)
            Rectangle {
                id: shadowDockPill
                visible: dockRoot.shadowCount > 0
                height: 28
                width: shadowDockRow.implicitWidth + 18
                radius: 14
                color: (shadowDockMa.containsMouse || dockRoot.pipVisible)
                    ? Qt.rgba(dockRoot.bgCol.r, dockRoot.bgCol.g, dockRoot.bgCol.b, 0.92)
                    : Qt.rgba(dockRoot.bgCol.r, dockRoot.bgCol.g, dockRoot.bgCol.b, 0.80)
                border.width: 1
                border.color: dockRoot.pipVisible
                    ? Qt.rgba(dockRoot.accentCol.r, dockRoot.accentCol.g, dockRoot.accentCol.b, 0.50)
                    : Qt.rgba(dockRoot.fgCol.r, dockRoot.fgCol.g, dockRoot.fgCol.b, 0.14)

                HoverHandler {
                    id: shadowHover
                    onHoveredChanged: {
                        if (hovered) {
                            pipCloseTimer.stop();
                            dockRoot.shadowDrawerOpen = true;
                        } else if (!dockRoot.shadowPipPinned && !pipHover.hovered) {
                            pipCloseTimer.restart();
                        }
                    }
                }

                Row {
                    id: shadowDockRow
                    anchors.centerIn: parent
                    spacing: 6

                    Rectangle {
                        width: 6
                        height: 6
                        radius: 3
                        anchors.verticalCenter: parent.verticalCenter
                        color: dockRoot.shadowPipAvailable ? "#34d399" : dockRoot.accentCol
                    }

                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Shadow (" + dockRoot.shadowCount + ")"
                        color: dockRoot.fgCol
                        font.pixelSize: 12
                        font.weight: Font.Medium
                    }
                }

                MouseArea {
                    id: shadowDockMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        dockRoot.shadowDrawerOpen = !dockRoot.shadowDrawerOpen;
                        dockRoot.peekShadow();
                    }
                }
            }
        }
    }
}
