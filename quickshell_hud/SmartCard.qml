import QtQuick

Item {
    id: cardRoot

    signal actionTriggered(string actionId, string value)
    signal dismissCardRequested()
    signal hoverChanged(bool hovered)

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

    property var themeColors: ({
        bg: "#101315",
        fg: "#cacccc",
        muted: "#6e747a",
        accent: "#798186",
        danger: "#de6145"
    })

    property bool copiedFlash: false
    property bool _localCopied: false

    readonly property alias hitTarget: cardHitBox
    readonly property bool isVisible: Boolean(cardState && cardState.visible)
    readonly property string variantName: String((cardState && (cardState.variant || cardState.kind)) || "info").toLowerCase()
    readonly property bool isConfirm: variantName === "confirm" || Boolean(cardState && cardState.requiresConfirm)
    readonly property bool isBriefing: variantName === "briefing" || variantName === "prep" || variantName === "digest"
    readonly property bool isProgress: variantName === "progress" || (cardState && Number(cardState.progress) >= 0)
    readonly property bool isAlert: variantName === "alert"
    readonly property bool isAmber: isConfirm || String((cardState && cardState.accent) || "").toLowerCase() === "amber"

    readonly property string titleText: String((cardState && cardState.title) || "")
    readonly property string bodyText: String((cardState && cardState.body) || "")
    readonly property string codeText: String((cardState && cardState.code) || "")
    readonly property string voiceHintText: {
        const vh = String((cardState && cardState.voiceHint) || "");
        if (vh.length > 0) return vh;
        return isConfirm ? "Say \"do it\" / \"send it\" or \"cancel\"" : "";
    }
    readonly property var summaryItems: (cardState && Array.isArray(cardState.summaryItems)) ? cardState.summaryItems : []
    readonly property real progressValue: {
        if (!cardState) return -1;
        if (cardState.progress !== undefined && cardState.progress !== null && Number(cardState.progress) >= 0) {
            return Math.max(0.0, Math.min(1.0, Number(cardState.progress)));
        }
        if (cardState.percent !== undefined && cardState.percent !== null && Number(cardState.percent) >= 0) {
            return Math.max(0.0, Math.min(1.0, Number(cardState.percent) / 100.0));
        }
        return -1;
    }
    readonly property int progressPercent: progressValue >= 0 ? Math.round(progressValue * 100) : 0
    readonly property string progressState: String((cardState && cardState.state) || "active").toLowerCase()
    readonly property string etaLabel: {
        if (!cardState) return "";
        const raw = String(cardState.etaText || "");
        if (raw.length > 0) return raw;
        const parts = [];
        const spd = Number(cardState.speedMbps || 0);
        if (spd > 0.05) parts.push(spd.toFixed(1) + " MB/s");
        const etaS = Math.round(Number(cardState.etaS || 0));
        if (etaS > 0) {
            if (etaS >= 3600) {
                parts.push(Math.floor(etaS / 3600) + "h " + Math.floor((etaS % 3600) / 60) + "m left");
            } else if (etaS >= 60) {
                parts.push(Math.ceil(etaS / 60) + "m left");
            } else {
                parts.push(etaS + "s left");
            }
        }
        return parts.join(" · ");
    }

    readonly property var actionList: {
        const raw = (cardState && Array.isArray(cardState.actions)) ? cardState.actions : [];
        if (raw.length > 0) return raw;
        if (isConfirm) {
            return [
                { id: "confirm", label: "Confirm", style: "primary" },
                { id: "cancel", label: "Cancel", style: "danger" }
            ];
        }
        if (isBriefing) {
            return [
                { id: "open", label: "Open" },
                { id: "snooze", label: "Snooze 5m", value: "5" },
                { id: "dismiss", label: "Dismiss" }
            ];
        }
        return [];
    }

    readonly property bool showCopied: copiedFlash || _localCopied

    readonly property color bgCol: Qt.color(themeColors.bg || "#101315")
    readonly property color fgCol: Qt.color(themeColors.fg || "#cacccc")
    readonly property color mutedCol: Qt.color(themeColors.muted || "#6e747a")
    readonly property color accentCol: Qt.color(themeColors.accent || "#798186")
    readonly property color dangerCol: Qt.color(themeColors.danger || "#de6145")
    readonly property color amberCol: "#f59e0b"
    readonly property color doneCol: "#34d399"
    readonly property color effectiveAccent: isAmber
        ? amberCol
        : isAlert
            ? dangerCol
            : (isProgress && progressState === "done")
                ? doneCol
                : (isProgress && progressState === "error")
                    ? dangerCol
                    : accentCol

    readonly property string badgeText: {
        if (isConfirm) return "CONFIRM";
        if (isAlert) return "ALERT";
        if (isProgress) return progressState === "done" ? "DONE" : (progressState === "error" ? "ERROR" : "LIVE");
        if (isBriefing) return "BRIEF";
        return "";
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
            return codeText.length > 0 ? codeText : bodyText;
        }
        return "";
    }

    Timer {
        id: localCopyTimer
        interval: 1200
        repeat: false
        onTriggered: cardRoot._localCopied = false
    }

    implicitWidth: cardRoot.isVisible ? cardBox.width : 0
    implicitHeight: cardRoot.isVisible ? cardBox.height : 0
    width: implicitWidth
    height: implicitHeight
    visible: cardBox.opacity > 0.01

    Item {
        id: cardHitBox
        anchors.centerIn: cardBox
        width: cardRoot.isVisible ? cardBox.width : 0
        height: cardRoot.isVisible ? cardBox.height : 0
    }

    Rectangle {
        id: cardBox
        anchors.horizontalCenter: parent.horizontalCenter
        y: cardRoot.isVisible ? 0 : 10
        opacity: cardRoot.isVisible ? 1.0 : 0.0

        width: 468
        height: cardCol.implicitHeight + 28
        radius: 16
        clip: true

        color: cardHover.hovered
            ? Qt.rgba(cardRoot.bgCol.r, cardRoot.bgCol.g, cardRoot.bgCol.b, 0.94)
            : Qt.rgba(cardRoot.bgCol.r, cardRoot.bgCol.g, cardRoot.bgCol.b, 0.86)
        border.width: cardRoot.isAmber || cardRoot.isAlert ? 1.5 : 1
        border.color: (cardRoot.isAmber || cardRoot.isAlert)
            ? Qt.rgba(cardRoot.effectiveAccent.r, cardRoot.effectiveAccent.g, cardRoot.effectiveAccent.b, cardHover.hovered ? 0.78 : 0.56)
            : cardHover.hovered
                ? Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.22)
                : Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.14)

        Behavior on opacity { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
        Behavior on y { NumberAnimation { duration: 200; easing.type: Easing.OutCubic } }
        Behavior on height { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }
        Behavior on border.color { ColorAnimation { duration: 160 } }

        HoverHandler {
            id: cardHover
            onHoveredChanged: cardRoot.hoverChanged(hovered)
        }

        // Subtle top glass / accent sheen
        Rectangle {
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.leftMargin: 16
            anchors.rightMargin: 16
            height: (cardRoot.isAmber || cardRoot.isAlert) ? 2 : 1
            color: (cardRoot.isAmber || cardRoot.isAlert)
                ? Qt.rgba(cardRoot.effectiveAccent.r, cardRoot.effectiveAccent.g, cardRoot.effectiveAccent.b, 0.72)
                : Qt.rgba(1, 1, 1, 0.09)
        }

        Column {
            id: cardCol
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.margins: 14
            spacing: 10

            // Header row: accent dot + optional badge + title + dismiss ×
            Item {
                width: parent.width
                height: 20

                Row {
                    anchors.left: parent.left
                    anchors.right: dismissBtn.left
                    anchors.rightMargin: 8
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 8

                    Rectangle {
                        id: statusDot
                        width: 7
                        height: 7
                        radius: 3.5
                        anchors.verticalCenter: parent.verticalCenter
                        color: cardRoot.effectiveAccent

                        SequentialAnimation on opacity {
                            running: cardRoot.isVisible && (cardRoot.isConfirm || (cardRoot.isProgress && cardRoot.progressState === "active"))
                            loops: Animation.Infinite
                            NumberAnimation { from: 0.45; to: 1.0; duration: 750; easing.type: Easing.InOutSine }
                            NumberAnimation { from: 1.0; to: 0.45; duration: 750; easing.type: Easing.InOutSine }
                        }
                    }

                    Rectangle {
                        visible: cardRoot.badgeText.length > 0
                        height: 16
                        width: badgeLbl.implicitWidth + 10
                        radius: 8
                        anchors.verticalCenter: parent.verticalCenter
                        color: Qt.rgba(cardRoot.effectiveAccent.r, cardRoot.effectiveAccent.g, cardRoot.effectiveAccent.b, 0.20)
                        border.width: 1
                        border.color: Qt.rgba(cardRoot.effectiveAccent.r, cardRoot.effectiveAccent.g, cardRoot.effectiveAccent.b, 0.48)

                        Text {
                            id: badgeLbl
                            anchors.centerIn: parent
                            text: cardRoot.badgeText
                            color: cardRoot.effectiveAccent
                            font.pixelSize: 9
                            font.weight: Font.Bold
                            font.letterSpacing: 0.6
                        }
                    }

                    Text {
                        width: Math.max(40, parent.width - (cardRoot.badgeText.length > 0 ? badgeLbl.implicitWidth + 33 : 15))
                        anchors.verticalCenter: parent.verticalCenter
                        text: cardRoot.titleText.length > 0 ? cardRoot.titleText : "Jarvis"
                        color: cardRoot.fgCol
                        font.pixelSize: 13
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                    }
                }

                Rectangle {
                    id: dismissBtn
                    width: 20
                    height: 20
                    radius: 10
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    color: dismissMa.containsMouse
                        ? Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.14)
                        : "transparent"

                    Text {
                        anchors.centerIn: parent
                        text: "×"
                        color: dismissMa.containsMouse ? cardRoot.fgCol : cardRoot.mutedCol
                        font.pixelSize: 13
                        font.weight: Font.Medium
                    }

                    MouseArea {
                        id: dismissMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: cardRoot.dismissCardRequested()
                    }
                }
            }

            // Body text
            Text {
                visible: cardRoot.bodyText.length > 0
                width: parent.width
                text: cardRoot.bodyText
                color: Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.90)
                font.pixelSize: 13
                lineHeight: 1.32
                wrapMode: Text.Wrap
                maximumLineCount: 8
                elide: Text.ElideRight
            }

            // Optional briefing bullet list
            Column {
                visible: cardRoot.summaryItems.length > 0
                width: parent.width
                spacing: 4

                Repeater {
                    model: cardRoot.summaryItems.slice(0, 5)

                    Row {
                        required property var modelData
                        width: cardCol.width
                        spacing: 7

                        Rectangle {
                            width: 4
                            height: 4
                            radius: 2
                            y: 7
                            color: cardRoot.effectiveAccent
                        }

                        Text {
                            width: parent.width - 11
                            text: typeof modelData === "string"
                                ? modelData
                                : String((modelData && (modelData.text || modelData.title || modelData.label)) || "")
                            color: Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.84)
                            font.pixelSize: 12
                            wrapMode: Text.Wrap
                            maximumLineCount: 2
                            elide: Text.ElideRight
                        }
                    }
                }
            }

            // Optional live progress bar + ETA readout
            Column {
                visible: cardRoot.isProgress && cardRoot.progressValue >= 0
                width: parent.width
                spacing: 5

                Item {
                    width: parent.width
                    height: 15

                    Text {
                        anchors.left: parent.left
                        anchors.verticalCenter: parent.verticalCenter
                        text: cardRoot.progressPercent + "%"
                        color: cardRoot.effectiveAccent
                        font.family: "monospace"
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }

                    Text {
                        visible: cardRoot.etaLabel.length > 0
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        text: cardRoot.etaLabel
                        color: cardRoot.mutedCol
                        font.pixelSize: 11
                        font.weight: Font.Medium
                    }
                }

                Rectangle {
                    id: progressTrack
                    width: parent.width
                    height: 6
                    radius: 3
                    clip: true
                    color: Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.12)

                    Rectangle {
                        height: parent.height
                        radius: 3
                        width: Math.max(0, progressTrack.width * cardRoot.progressValue)
                        color: cardRoot.effectiveAccent

                        Behavior on width {
                            NumberAnimation { duration: 220; easing.type: Easing.OutCubic }
                        }
                    }
                }
            }

            // Optional monospace code block box (up to 6 lines)
            Rectangle {
                visible: cardRoot.codeText.length > 0
                width: parent.width
                height: codeLbl.implicitHeight + 16
                radius: 10
                color: Qt.rgba(0, 0, 0, 0.28)
                border.width: 1
                border.color: Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.10)

                Text {
                    id: codeLbl
                    anchors.fill: parent
                    anchors.margins: 8
                    text: cardRoot.codeText
                    color: cardRoot.fgCol
                    font.family: "monospace"
                    font.pixelSize: 12
                    lineHeight: 1.28
                    wrapMode: Text.WrapAnywhere
                    maximumLineCount: 6
                    elide: Text.ElideRight
                }
            }

            // Action chip row
            Flow {
                visible: cardRoot.actionList.length > 0
                width: parent.width
                spacing: 6

                Repeater {
                    model: cardRoot.actionList

                    Rectangle {
                        required property var modelData
                        readonly property string actId: cardRoot.normActionId(modelData)
                        readonly property string actLabel: cardRoot.normActionLabel(modelData)
                        readonly property string actValue: cardRoot.normActionValue(modelData)
                        readonly property string actStyle: cardRoot.normActionStyle(modelData)
                        readonly property bool isCopyChip: actId === "copy"
                        readonly property bool isPrimaryChip: actStyle === "primary"
                        readonly property bool isDangerChip: actStyle === "danger" || actId === "revert" || actId === "cancel"

                        height: 26
                        width: chipText.implicitWidth + 20
                        radius: 13
                        color: (isCopyChip && cardRoot.showCopied)
                            ? Qt.rgba(cardRoot.effectiveAccent.r, cardRoot.effectiveAccent.g, cardRoot.effectiveAccent.b, 0.28)
                            : isPrimaryChip
                                ? Qt.rgba(cardRoot.effectiveAccent.r, cardRoot.effectiveAccent.g, cardRoot.effectiveAccent.b, chipMa.containsMouse ? 0.42 : 0.28)
                                : chipMa.containsMouse
                                    ? (isDangerChip
                                        ? Qt.rgba(cardRoot.dangerCol.r, cardRoot.dangerCol.g, cardRoot.dangerCol.b, 0.22)
                                        : Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.16))
                                    : Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.08)
                        border.width: 1
                        border.color: (isCopyChip && cardRoot.showCopied)
                            ? Qt.rgba(cardRoot.effectiveAccent.r, cardRoot.effectiveAccent.g, cardRoot.effectiveAccent.b, 0.55)
                            : isPrimaryChip
                                ? Qt.rgba(cardRoot.effectiveAccent.r, cardRoot.effectiveAccent.g, cardRoot.effectiveAccent.b, chipMa.containsMouse ? 0.85 : 0.62)
                                : chipMa.containsMouse
                                    ? (isDangerChip
                                        ? Qt.rgba(cardRoot.dangerCol.r, cardRoot.dangerCol.g, cardRoot.dangerCol.b, 0.55)
                                        : Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.24))
                                    : Qt.rgba(cardRoot.fgCol.r, cardRoot.fgCol.g, cardRoot.fgCol.b, 0.12)

                        Text {
                            id: chipText
                            anchors.centerIn: parent
                            text: (isCopyChip && cardRoot.showCopied) ? "Copied ✓" : actLabel
                            color: (isDangerChip && chipMa.containsMouse)
                                ? cardRoot.dangerCol
                                : cardRoot.fgCol
                            font.pixelSize: 11
                            font.weight: isPrimaryChip ? Font.DemiBold : Font.Medium
                        }

                        MouseArea {
                            id: chipMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (isCopyChip) {
                                    cardRoot._localCopied = true;
                                    localCopyTimer.restart();
                                }
                                cardRoot.actionTriggered(actId, actValue);
                            }
                        }
                    }
                }
            }

            // Optional voice confirmation hint
            Text {
                visible: cardRoot.voiceHintText.length > 0
                width: parent.width
                text: cardRoot.voiceHintText
                color: cardRoot.mutedCol
                font.pixelSize: 10
                elide: Text.ElideRight
            }
        }
    }
}
