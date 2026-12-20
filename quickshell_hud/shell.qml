import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

ShellRoot {
    id: root

    property var annotations: []
    property var ghostState: ({
        visible: false,
        x: 0,
        y: 0,
        clicking: false,
        label: ""
    })
    property var themeColors: ({
        bg: "#101315",
        fg: "#cacccc",
        muted: "#6e747a",
        accent: "#798186",
        danger: "#de6145"
    })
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

    property bool inputOpen: false
    property bool controlCenterOpen: false
    property bool lassoActive: false
    property string liveCaption: ""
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
    property var jobs: []
    property var shadowWindows: []
    property string shadowPipPath: "/dev/shm/jarvis_shadow_pip.jpg"
    property bool shadowPipAvailable: false
    property int shadowPipTick: 0
    property var remindersList: []
    property var serviceHealth: ({
        strata: { ok: false, latency_ms: 0, detail: "" },
        edge: { ok: false, detail: "" },
        sentinel: { ok: false, detail: "" },
        cdp: { ok: false, detail: "" },
        hud: { ok: true, detail: "" }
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
    property bool copiedFlash: false

    // Shared walkthrough state synced cleanly across monitors
    property var walkthroughSteps: []
    property int walkthroughIndex: -1
    property string walkthroughId: ""
    readonly property int walkthroughTotal: Array.isArray(walkthroughSteps) ? walkthroughSteps.length : 0
    readonly property bool walkthroughActive: walkthroughTotal > 0 && walkthroughIndex >= 0 && walkthroughIndex < walkthroughTotal

    property bool islandHovered: false
    property bool cardHovered: false
    property bool dockHovered: false

    readonly property var controlCenterItems: {
        const items = [];
        for (let i = 0; i < remindersList.length; ++i) {
            const r = remindersList[i];
            if (!r || r.state === "done") continue;
            items.push({
                id: String(r.id || ("rem_" + i)),
                kind: "reminder",
                title: String(r.text || "Reminder"),
                detail: String(r.state || "upcoming")
            });
        }
        for (let j = 0; j < jobs.length; ++j) {
            const jb = jobs[j];
            if (!jb || isTerminalJobStatus(jb.status)) continue;
            items.push({
                id: String(jb.job_id || ("job_" + j)),
                kind: String(jb.kind || "job"),
                title: String(jb.title || jb.job_id || "Task"),
                detail: String(jb.eta_text || jb.detail || "")
            });
        }
        return items;
    }

    function sendBridge(payload) {
        hudBridge.write(JSON.stringify(payload) + "\n");
    }

    function syncWalkthroughFlag() {
        root.sendBridge({
            walkthrough_state: {
                active: root.walkthroughActive,
                walkthrough_id: root.walkthroughId,
                step_index: root.walkthroughIndex,
                total_steps: root.walkthroughTotal
            }
        });
    }

    function startWalkthrough(steps, id) {
        if (!Array.isArray(steps) || steps.length === 0) {
            stopWalkthrough();
            return;
        }
        root.walkthroughId = String(id || ("wt_" + Date.now()));
        root.walkthroughSteps = steps;
        root.walkthroughIndex = 0;
        root.syncWalkthroughFlag();
    }

    function advanceWalkthrough() {
        if (!root.walkthroughActive) return false;
        const nextIdx = root.walkthroughIndex + 1;
        if (nextIdx >= root.walkthroughTotal) {
            const doneId = root.walkthroughId;
            const total = root.walkthroughTotal;
            root.walkthroughIndex = -1;
            root.walkthroughSteps = [];
            root.walkthroughId = "";
            root.syncWalkthroughFlag();
            root.sendBridge({
                walkthrough_advance: {
                    walkthrough_id: doneId,
                    step_index: total,
                    total_steps: total,
                    done: true
                }
            });
            return true;
        }
        root.walkthroughIndex = nextIdx;
        root.syncWalkthroughFlag();
        root.sendBridge({
            walkthrough_advance: {
                walkthrough_id: root.walkthroughId,
                step_index: nextIdx,
                total_steps: root.walkthroughTotal,
                done: false
            }
        });
        return true;
    }

    function stopWalkthrough() {
        if (!root.walkthroughActive && root.walkthroughSteps.length === 0) return;
        root.walkthroughIndex = -1;
        root.walkthroughSteps = [];
        root.walkthroughId = "";
        root.syncWalkthroughFlag();
    }

    function handleGlobalClick(px, py, button) {
        if (button && String(button).toLowerCase() !== "left") return false;
        if (!root.walkthroughActive) return false;
        const st = root.walkthroughSteps[root.walkthroughIndex];
        if (!st) return false;
        const cx = Number(st.x || 0);
        const cy = Number(st.y || 0);
        const rw = Math.max(44, (Number(st.w) || 56) + 26);
        const rh = Math.max(44, (Number(st.h) || 56) + 22);
        if (px >= (cx - rw / 2) && px <= (cx + rw / 2) && py >= (cy - rh / 2) && py <= (cy + rh / 2)) {
            return root.advanceWalkthrough();
        }
        return false;
    }

    function friendlyToolLabel(rawName) {
        const s = String(rawName || "").toLowerCase();
        if (!s) return "Working";
        if (s.indexOf("delegate_to_june") >= 0) return "Asking June";
        if (s.indexOf("switch_workspace") >= 0) return "Switching workspace";
        if (s.indexOf("media_control") >= 0) return "Media";
        if (s.indexOf("perceive") >= 0) return "Reading screen";
        if (s.indexOf("locate_and_annotate") >= 0 || s.indexOf("annotate") >= 0) return "Highlighting";
        if (s.indexOf("desktop_act") >= 0) return "Acting on screen";
        if (s.indexOf("shadow") >= 0) return "Background app";
        if (s.indexOf("agy") >= 0) return "Coding";
        if (s.indexOf("terminal") >= 0) return "Running command";
        return "Working";
    }

    function isTerminalJobStatus(status) {
        const st = String(status || "").toLowerCase();
        return st === "completed" || st === "done" || st === "ready" || st === "reverted" || st === "failed" || st === "error" || st === "cancelled";
    }

    function upsertJob(jobPayload) {
        const jid = String(jobPayload.job_id || ("job_" + Date.now()));
        const status = String(jobPayload.status || jobPayload.state || "running");
        const now = Date.now();
        let prog = -1;
        if (jobPayload.progress !== undefined && jobPayload.progress !== null) {
            prog = Math.max(0.0, Math.min(1.0, Number(jobPayload.progress)));
        } else if (jobPayload.percent !== undefined && jobPayload.percent !== null) {
            prog = Math.max(0.0, Math.min(1.0, Number(jobPayload.percent) / 100.0));
        }
        const item = {
            job_id: jid,
            kind: String(jobPayload.kind || "job"),
            title: String(jobPayload.title || jid),
            detail: String(jobPayload.detail || ""),
            eta_text: String(jobPayload.eta_text || jobPayload.etaText || ""),
            progress: prog,
            status: status,
            files: Array.isArray(jobPayload.files)
                ? jobPayload.files
                : (typeof jobPayload.files === "number" ? jobPayload.files : []),
            actions: Array.isArray(jobPayload.actions) ? jobPayload.actions : [],
            finishedAt: isTerminalJobStatus(status) ? now : 0
        };
        const next = root.jobs.filter(j => j.job_id !== jid);
        next.push(item);
        if (next.length > 6) {
            next.splice(0, next.length - 6);
        }
        root.jobs = next;
    }

    function removeJob(jobId) {
        const target = String(jobId || "");
        root.jobs = root.jobs.filter(j => j.job_id !== target);
    }

    function upsertReminder(msg) {
        const rid = String(msg.id || ("rem_" + Date.now()));
        const state = String(msg.state || "upcoming").toLowerCase();
        const rest = root.remindersList.filter(r => r.id !== rid);
        if (state !== "done" && state !== "cancelled") {
            rest.push({
                id: rid,
                text: String(msg.text || "Reminder"),
                due_ts: Number(msg.due_ts || 0),
                state: state
            });
        }
        root.remindersList = rest;
    }

    function dismissIsland() {
        islandAutoHide.stop();
        root.inputOpen = false;
        root.controlCenterOpen = false;
        root.liveCaption = "";
        root.islandState = Object.assign({}, root.islandState, {
            active: false,
            mode: "idle",
            text: "",
            toolName: "",
            waveform: 0.0,
            followupMs: 0
        });
        root.sendBridge({ dismiss: true });
    }

    function dismissCard() {
        const prevId = String((root.cardState && root.cardState.id) || "");
        cardAutoHide.stop();
        root.cardState = Object.assign({}, root.cardState, { visible: false });
        if (prevId.length > 0) {
            root.sendBridge({ card_action: "dismiss", card_id: prevId });
        }
    }

    function handleCardAction(actionId, value) {
        const aid = String(actionId || "").toLowerCase();
        const val = String(value || "");
        const cid = String((root.cardState && root.cardState.id) || "");
        if (aid === "copy") {
            const copyPayload = val || root.cardState.copyText || root.cardState.code || root.cardState.body || "";
            root.sendBridge({ copy_clipboard: copyPayload });
        } else if (aid === "open" || aid === "open_path") {
            root.sendBridge({ card_action: "open", card_id: cid, value: val });
            if (val.length > 0) root.sendBridge({ open_path: val });
        } else if (aid === "undo") {
            root.sendBridge({ card_action: "undo", card_id: cid, value: val });
            root.sendBridge({ undo: true });
        } else if (aid === "revert" || aid === "revert_agy") {
            root.sendBridge({ card_action: "undo", card_id: cid, value: val });
            root.sendBridge({ revert_agy: val || true });
        } else if (aid === "summon" || aid === "summon_shadow") {
            root.sendBridge({ card_action: "summon", card_id: cid, value: val });
            root.sendBridge({ summon_shadow: val });
        } else if (aid === "peek" || aid === "peek_shadow") {
            root.sendBridge({ peek_shadow: true });
        } else if (aid === "cancel" || aid === "cancel_watcher") {
            root.sendBridge({ card_action: "cancel", card_id: cid, value: val });
            root.sendBridge({ cancel_watcher: val });
            if (root.cardState.variant === "confirm" || root.cardState.requiresConfirm) {
                cardAutoHide.stop();
                root.cardState = Object.assign({}, root.cardState, { visible: false });
            }
        } else if (aid === "confirm" || aid === "approve" || aid === "send") {
            root.sendBridge({ card_action: "confirm", card_id: cid, value: val });
            cardAutoHide.stop();
            root.cardState = Object.assign({}, root.cardState, { visible: false });
        } else if (aid === "snooze") {
            root.sendBridge({ card_action: "snooze", card_id: cid, value: val || "5" });
            cardAutoHide.stop();
            root.cardState = Object.assign({}, root.cardState, { visible: false });
        } else if (aid === "dismiss" || aid === "hide") {
            root.dismissCard();
        } else if (aid.length > 0) {
            root.sendBridge({ card_action: aid, value: val, card_id: cid });
        }
    }

    function handleCommand(raw) {
        let msg = null;
        try {
            msg = JSON.parse(String(raw || "").trim());
        } catch (e) {
            return;
        }
        if (!msg || typeof msg !== "object") return;

        const t = String(msg.type || "");
        const now = Date.now();

        if (t === "theme") {
            root.themeColors = {
                bg: String(msg.bg || root.themeColors.bg),
                fg: String(msg.fg || root.themeColors.fg),
                muted: String(msg.muted || root.themeColors.muted),
                accent: String(msg.accent || root.themeColors.accent),
                danger: String(msg.danger || root.themeColors.danger)
            };
            return;
        }

        if (t === "waveform") {
            const lvl = Math.max(0.0, Math.min(1.0, Number(msg.level || 0.0)));
            const next = Object.assign({}, root.islandState);
            next.waveform = lvl;
            root.islandState = next;
            root.statusMeta = Object.assign({}, root.statusMeta, { micLevel: lvl });
            return;
        }

        if (t === "toast_copied") {
            if (msg.ok !== false) {
                root.copiedFlash = true;
                copiedFlashTimer.restart();
            }
            return;
        }

        if (t === "click") {
            root.handleGlobalClick(Number(msg.x || 0), Number(msg.y || 0), String(msg.button || "left"));
            return;
        }

        if (t === "walkthrough_start") {
            root.startWalkthrough(Array.isArray(msg.steps) ? msg.steps : [], msg.walkthrough_id || msg.id || "");
            return;
        }

        if (t === "walkthrough_advance") {
            if (msg.done) {
                root.stopWalkthrough();
            } else if (msg.step_index !== undefined && root.walkthroughActive) {
                const idx = Number(msg.step_index);
                if (idx >= root.walkthroughTotal) {
                    root.stopWalkthrough();
                } else if (idx >= 0) {
                    root.walkthroughIndex = idx;
                }
            }
            return;
        }

        if (t === "walkthrough_stop") {
            root.stopWalkthrough();
            return;
        }

        if (t === "lasso_open") {
            root.controlCenterOpen = false;
            root.inputOpen = false;
            root.lassoActive = true;
            return;
        }

        if (t === "lasso_close") {
            root.lassoActive = false;
            return;
        }

        if (t === "toggle_control_center" || t === "control_center") {
            const nextOpen = msg.open !== undefined ? Boolean(msg.open) : !root.controlCenterOpen;
            root.controlCenterOpen = nextOpen;
            if (nextOpen) {
                root.inputOpen = false;
                root.islandState = Object.assign({}, root.islandState, { active: true });
                islandAutoHide.stop();
            }
            return;
        }

        if (t === "service_health" && msg.services && typeof msg.services === "object") {
            root.serviceHealth = Object.assign({}, root.serviceHealth, msg.services, {
                hud: { ok: true, detail: "live" }
            });
            return;
        }

        if (t === "quiet_mode") {
            root.statusMeta = Object.assign({}, root.statusMeta, { quietMode: Boolean(msg.enabled) });
            return;
        }

        if (t === "sentinel_enabled") {
            root.statusMeta = Object.assign({}, root.statusMeta, { sentinelEnabled: Boolean(msg.enabled) });
            return;
        }

        if (t === "reminder_tick") {
            root.upsertReminder(msg);
            return;
        }

        if (t === "calibration_state") {
            root.statusMeta = Object.assign({}, root.statusMeta, {
                calibrating: Boolean(msg.calibrating),
                calibStatus: String(msg.status || "")
            });
            return;
        }

        if (t === "shadow_pip_meta") {
            if (msg.path) root.shadowPipPath = String(msg.path);
            if (msg.available !== undefined) root.shadowPipAvailable = Boolean(msg.available);
            if (msg.tick !== undefined) root.shadowPipTick = Number(msg.tick);
            return;
        }

        if (t === "flow_state") {
            if (msg.quiet_mode !== undefined) {
                root.statusMeta = Object.assign({}, root.statusMeta, { quietMode: Boolean(msg.quiet_mode) });
            }
            return;
        }

        if (t === "action_ack") {
            const ackId = String(msg.card_id || "");
            const ackAct = String(msg.action || "").toLowerCase();
            if (ackId && root.cardState.id === ackId && (ackAct === "confirm" || ackAct === "cancel" || ackAct === "dismiss" || ackAct === "snooze")) {
                cardAutoHide.stop();
                root.cardState = Object.assign({}, root.cardState, { visible: false });
            }
            return;
        }

        if (t === "annotate") {
            const ttl = Number(msg.auto_expire_ms || 4500);
            const item = {
                id: String(msg.id || ("ann_" + now + "_" + Math.random())),
                kind: String(msg.kind || "ring"),
                x: Number(msg.x || 0),
                y: Number(msg.y || 0),
                w: Number(msg.w || 64),
                h: Number(msg.h || 64),
                fromX: msg.from_x !== undefined ? Number(msg.from_x) : -1,
                fromY: msg.from_y !== undefined ? Number(msg.from_y) : -1,
                label: String(msg.label || ""),
                step: msg.step !== undefined ? String(msg.step) : "",
                color: String(msg.color || root.themeColors.accent),
                spotlight: Boolean(msg.spotlight),
                expiresAt: now + Math.max(400, ttl)
            };
            const list = root.annotations.filter(a => a.expiresAt > now && a.id !== item.id);
            list.push(item);
            root.annotations = list;
        } else if (t === "clear" || t === "clear_annotations") {
            root.annotations = [];
            root.stopWalkthrough();
            root.ghostState = {
                visible: false,
                x: root.ghostState.x,
                y: root.ghostState.y,
                clicking: false,
                label: ""
            };
        } else if (t === "ghost_cursor") {
            const vis = msg.visible !== false;
            root.ghostState = {
                visible: vis,
                x: Number(msg.x !== undefined ? msg.x : root.ghostState.x),
                y: Number(msg.y !== undefined ? msg.y : root.ghostState.y),
                clicking: Boolean(msg.clicking),
                label: msg.label !== undefined ? String(msg.label) : (vis ? String(root.ghostState.label || "") : "")
            };
        } else if (t === "caption") {
            const txt = String(msg.text !== undefined ? msg.text : (msg.caption || ""));
            root.liveCaption = txt;
            if (msg.active !== false) {
                const next = Object.assign({}, root.islandState);
                next.active = true;
                next.mode = "listening";
                next.followupMs = 0;
                root.islandState = next;
                islandAutoHide.stop();
            }
        } else if (t === "island" || t === "state") {
            const next = Object.assign({}, root.islandState);
            if (msg.active !== undefined) next.active = Boolean(msg.active);
            if (msg.mode !== undefined) {
                next.mode = String(msg.mode);
                if (next.mode !== "idle") next.active = true;
                if (next.mode === "idle") {
                    next.waveform = 0.0;
                    root.liveCaption = "";
                } else if (next.mode !== "listening") {
                    root.liveCaption = "";
                }
            }
            if (msg.text !== undefined) next.text = String(msg.text);
            if (msg.tool_name !== undefined) next.toolName = String(msg.tool_name);
            if (msg.agy_job !== undefined) next.agyJob = String(msg.agy_job);
            if (msg.agy_detail !== undefined) next.agyDetail = String(msg.agy_detail);
            if (msg.shadow_count !== undefined) next.shadowCount = Number(msg.shadow_count);
            if (msg.waveform !== undefined) next.waveform = Number(msg.waveform);
            if (msg.followup_ms !== undefined) {
                next.followupMs = Math.max(0, Number(msg.followup_ms));
                if (next.followupMs > 0) next.followupTick = (next.followupTick || 0) + 1;
            } else if (next.mode !== "followup") {
                next.followupMs = 0;
            }
            root.islandState = next;
            if (msg.auto_hide_ms) {
                islandAutoHide.interval = Math.max(400, Number(msg.auto_hide_ms));
                islandAutoHide.restart();
            } else {
                islandAutoHide.stop();
            }
        } else if (t === "tool") {
            const next = Object.assign({}, root.islandState);
            const ev = String(msg.event || "");
            const data = msg.data || {};
            const completed = ev.indexOf("complete") >= 0 || ev.indexOf("result") >= 0 || ev.indexOf("error") >= 0 || ev.indexOf("fail") >= 0;
            next.active = true;
            next.followupMs = 0;
            next.mode = completed ? "thinking" : "tool";
            root.liveCaption = "";
            if (completed) {
                next.toolName = "";
                next.text = "Thinking";
            } else {
                next.toolName = friendlyToolLabel(data.tool || data.name || "");
                next.text = next.toolName;
            }
            root.islandState = next;
            islandAutoHide.stop();
        } else if (t === "agy_progress") {
            const next = Object.assign({}, root.islandState);
            next.active = true;
            next.followupMs = 0;
            next.mode = msg.done ? "done" : "agy";
            next.agyJob = String(msg.job_id || "agy");
            next.agyDetail = String(msg.detail || msg.status || "");
            next.text = next.agyDetail || "Coding";
            root.islandState = next;
            root.upsertJob({
                job_id: next.agyJob,
                kind: "agy",
                title: "agy",
                detail: next.agyDetail || (msg.done ? "Done" : "Working"),
                status: msg.done ? "done" : "running",
                files: Array.isArray(msg.files) ? msg.files : [],
                actions: Array.isArray(msg.actions) ? msg.actions : []
            });
            if (msg.done) {
                islandAutoHide.interval = 2800;
                islandAutoHide.restart();
            }
        } else if (t === "card") {
            const variant = String(msg.variant || msg.kind || "info").toLowerCase();
            const isConfirm = variant === "confirm" || Boolean(msg.requires_confirm);
            root.cardState = {
                visible: msg.visible !== false,
                id: String(msg.id || ("card_" + now)),
                variant: variant,
                accent: String(msg.accent || (isConfirm ? "amber" : "")),
                tier: String(msg.tier || "actionable"),
                source: String(msg.source || ""),
                requiresConfirm: isConfirm,
                timeoutS: Number(msg.timeout_s || 0),
                title: String(msg.title || "Jarvis"),
                body: String(msg.body || ""),
                code: String(msg.code || ""),
                copyText: String(msg.copy_text || msg.code || msg.body || ""),
                voiceHint: String(msg.voice_hint || ""),
                summaryItems: Array.isArray(msg.summary_items) ? msg.summary_items : [],
                progress: (msg.progress !== undefined && msg.progress !== null) ? Number(msg.progress) : -1,
                percent: (msg.percent !== undefined && msg.percent !== null) ? Number(msg.percent) : -1,
                speedMbps: Number(msg.speed_mbps || 0),
                etaS: Number(msg.eta_s || 0),
                etaText: String(msg.eta_text || ""),
                state: String(msg.state || "active"),
                actions: Array.isArray(msg.actions) ? msg.actions : []
            };
            if (root.cardState.visible) {
                const defaultHide = isConfirm ? 30000 : 12000;
                const hideMs = Number(msg.auto_hide_ms !== undefined ? msg.auto_hide_ms : defaultHide);
                if (hideMs > 0) {
                    cardAutoHide.interval = Math.max(800, hideMs);
                    cardAutoHide.restart();
                } else {
                    cardAutoHide.stop();
                }
            } else {
                cardAutoHide.stop();
            }
        } else if (t === "card_clear" || t === "card_dismiss") {
            const targetId = String(msg.id || "");
            if (!targetId || targetId === root.cardState.id) {
                cardAutoHide.stop();
                root.cardState = Object.assign({}, root.cardState, { visible: false });
            }
        } else if (t === "job_update") {
            root.upsertJob(msg);
        } else if (t === "job_remove") {
            root.removeJob(msg.job_id);
        } else if (t === "open_input") {
            root.controlCenterOpen = false;
            root.inputOpen = true;
            const next = Object.assign({}, root.islandState);
            next.active = true;
            root.islandState = next;
            islandAutoHide.stop();
        } else if (t === "status_meta") {
            const wins = Array.isArray(msg.shadow_windows)
                ? msg.shadow_windows
                : (Array.isArray(msg.shadowWindows) ? msg.shadowWindows : root.shadowWindows);
            const sCount = msg.shadow_count !== undefined
                ? Number(msg.shadow_count)
                : (msg.shadowCount !== undefined ? Number(msg.shadowCount) : wins.length);
            root.shadowWindows = wins;
            root.statusMeta = Object.assign({}, root.statusMeta, {
                quietMode: Boolean(msg.quiet_mode !== undefined ? msg.quiet_mode : msg.quietMode),
                sentinelEnabled: msg.sentinel_enabled !== undefined
                    ? Boolean(msg.sentinel_enabled)
                    : (msg.sentinelEnabled !== undefined ? Boolean(msg.sentinelEnabled) : root.statusMeta.sentinelEnabled),
                audioMode: String(msg.audio_mode !== undefined ? msg.audio_mode : (msg.audioMode || "")),
                shadowCount: sCount,
                shadowWindows: wins,
                canUndo: Boolean(msg.can_undo !== undefined ? msg.can_undo : msg.canUndo),
                undoLabel: String(msg.undo_label !== undefined ? msg.undo_label : (msg.undoLabel || ""))
            });
            root.islandState = Object.assign({}, root.islandState, { shadowCount: sCount });
        } else if (t === "panic") {
            root.annotations = [];
            root.stopWalkthrough();
            root.lassoActive = false;
            root.controlCenterOpen = false;
            root.ghostState = { visible: false, x: 0, y: 0, clicking: false, label: "" };
            root.inputOpen = false;
            root.liveCaption = "";
            root.islandState = Object.assign({}, root.islandState, {
                active: true,
                mode: "halted",
                text: "Stopped",
                toolName: "",
                agyJob: "",
                agyDetail: "",
                waveform: 0.0,
                followupMs: 0
            });
            islandAutoHide.interval = Number(msg.flash_ms || 800);
            islandAutoHide.restart();
        }
    }

    Timer {
        id: expiryTimer
        interval: 250
        repeat: true
        running: root.annotations.length > 0
        onTriggered: {
            const now = Date.now();
            const kept = root.annotations.filter(a => a.expiresAt > now);
            if (kept.length !== root.annotations.length) {
                root.annotations = kept;
            }
        }
    }

    Timer {
        id: islandAutoHide
        interval: 1500
        repeat: false
        onTriggered: {
            if (root.islandHovered || root.inputOpen || root.controlCenterOpen) {
                islandAutoHide.restart();
                return;
            }
            root.liveCaption = "";
            root.islandState = Object.assign({}, root.islandState, {
                active: false,
                mode: "idle",
                text: "",
                toolName: "",
                waveform: 0.0,
                followupMs: 0
            });
        }
    }

    Timer {
        id: cardAutoHide
        interval: 12000
        repeat: false
        onTriggered: {
            if (root.cardHovered) {
                cardAutoHide.restart();
                return;
            }
            cardAutoHide.stop();
            root.cardState = Object.assign({}, root.cardState, { visible: false });
        }
    }

    Timer {
        id: jobSweepTimer
        interval: 2000
        repeat: true
        running: root.jobs.length > 0
        onTriggered: {
            if (root.dockHovered) return;
            const now = Date.now();
            const kept = root.jobs.filter(j => !(j.finishedAt > 0 && (now - j.finishedAt) > 18000));
            if (kept.length !== root.jobs.length) {
                root.jobs = kept;
            }
        }
    }

    Timer {
        id: copiedFlashTimer
        interval: 1200
        repeat: false
        onTriggered: root.copiedFlash = false
    }

    Process {
        id: hudBridge
        running: true
        stdinEnabled: true
        command: ["/usr/bin/python3", Qt.resolvedUrl("hud_bridge.py").toString().replace("file://", "")]
        stdout: SplitParser {
            onRead: data => root.handleCommand(data)
        }
        onExited: (code, status) => {
            restartTimer.restart();
        }
    }

    Timer {
        id: restartTimer
        interval: 1000
        repeat: false
        onTriggered: hudBridge.running = true
    }

    Variants {
        model: Quickshell.screens

        PanelWindow {
            id: overlayWin
            required property var modelData
            screen: modelData

            anchors {
                top: true
                bottom: true
                left: true
                right: true
            }

            WlrLayershell.namespace: "jarvis-apex-hud"
            WlrLayershell.layer: WlrLayer.Overlay
            WlrLayershell.keyboardFocus: (root.inputOpen || root.lassoActive) ? WlrKeyboardFocus.Exclusive : WlrKeyboardFocus.None
            exclusionMode: ExclusionMode.Ignore
            color: "transparent"

            // Hardware click-through everywhere except active cockpit surfaces
            mask: Region {
                item: (island.hitTarget.width > 0 && island.hitTarget.height > 0) ? island.hitTarget : null
                Region { item: (smartCard.hitTarget.width > 0 && smartCard.hitTarget.height > 0) ? smartCard.hitTarget : null }
                Region { item: (jobDock.hitTarget.width > 0 && jobDock.hitTarget.height > 0) ? jobDock.hitTarget : null }
                Region { item: (lassoOverlay.hitTarget.width > 0 && lassoOverlay.hitTarget.height > 0) ? lassoOverlay.hitTarget : null }
            }

            GuidanceCanvas {
                id: guidanceCanvas
                anchors.fill: parent
                annotations: root.annotations
                walkthroughSteps: root.walkthroughSteps
                walkthroughIndex: root.walkthroughIndex
                walkthroughId: root.walkthroughId
                themeColors: root.themeColors
                onWalkthroughAdvanced: (idx, total) => {
                    if (idx !== root.walkthroughIndex) root.walkthroughIndex = idx;
                }
                onWalkthroughCompleted: root.stopWalkthrough()
            }

            GhostCursor {
                anchors.fill: parent
                ghostState: root.ghostState
                themeColors: root.themeColors
            }

            LassoOverlay {
                id: lassoOverlay
                anchors.fill: parent
                active: root.lassoActive
                logicalWidth: (overlayWin.modelData && overlayWin.modelData.width > 0) ? overlayWin.modelData.width : 2560
                logicalHeight: (overlayWin.modelData && overlayWin.modelData.height > 0) ? overlayWin.modelData.height : 1440
                themeColors: root.themeColors
                onLassoSelected: (x, y, w, h, mode) => {
                    root.lassoActive = false;
                    root.sendBridge({ lasso_roi: { x: x, y: y, w: w, h: h, mode: mode } });
                }
                onLassoCancelled: {
                    root.lassoActive = false;
                }
            }

            Column {
                id: cockpitColumn
                anchors.bottom: parent.bottom
                anchors.bottomMargin: 24
                anchors.horizontalCenter: parent.horizontalCenter
                spacing: 8

                JobDock {
                    id: jobDock
                    anchors.horizontalCenter: parent.horizontalCenter
                    jobs: root.jobs
                    shadowWindows: root.shadowWindows
                    shadowPipPath: root.shadowPipPath
                    shadowPipAvailable: root.shadowPipAvailable
                    shadowPipTick: root.shadowPipTick
                    themeColors: root.themeColors
                    onActionTriggered: (actionId, value) => root.handleCardAction(actionId, value)
                    onJobDismissed: jobId => root.removeJob(jobId)
                    onSummonShadow: query => root.sendBridge({ summon_shadow: query })
                    onCloseShadow: query => root.sendBridge({ close_shadow: query })
                    onPeekShadow: root.sendBridge({ peek_shadow: true })
                    onShadowPipActiveChanged: active => root.sendBridge({ shadow_pip_active: active, fps: 2.0 })
                    onHoverChanged: hovered => { root.dockHovered = hovered; }
                }

                SmartCard {
                    id: smartCard
                    anchors.horizontalCenter: parent.horizontalCenter
                    cardState: root.cardState
                    themeColors: root.themeColors
                    copiedFlash: root.copiedFlash
                    onActionTriggered: (actionId, value) => root.handleCardAction(actionId, value)
                    onDismissCardRequested: root.dismissCard()
                    onHoverChanged: hovered => { root.cardHovered = hovered; }
                }

                DynamicIsland {
                    id: island
                    anchors.horizontalCenter: parent.horizontalCenter
                    islandState: root.islandState
                    statusMeta: root.statusMeta
                    serviceHealth: root.serviceHealth
                    activeItems: root.controlCenterItems
                    controlCenterOpen: root.controlCenterOpen
                    themeColors: root.themeColors
                    inputOpen: root.inputOpen
                    liveCaption: root.liveCaption
                    onDismissRequested: root.dismissIsland()
                    onTextSubmitted: text => {
                        root.inputOpen = false;
                        root.sendBridge({ text_input: text });
                    }
                    onToggleInputRequested: {
                        root.controlCenterOpen = false;
                        root.inputOpen = !root.inputOpen;
                        if (root.inputOpen) {
                            const next = Object.assign({}, root.islandState);
                            next.active = true;
                            root.islandState = next;
                            islandAutoHide.stop();
                        }
                    }
                    onToggleControlCenterRequested: {
                        root.inputOpen = false;
                        root.controlCenterOpen = !root.controlCenterOpen;
                        if (root.controlCenterOpen) {
                            root.islandState = Object.assign({}, root.islandState, { active: true });
                            islandAutoHide.stop();
                        }
                    }
                    onUndoRequested: root.sendBridge({ undo: true })
                    onToggleQuietRequested: {
                        const nextQuiet = !Boolean(root.statusMeta.quietMode);
                        root.statusMeta = Object.assign({}, root.statusMeta, { quietMode: nextQuiet });
                        root.sendBridge({ toggle_quiet: nextQuiet });
                    }
                    onToggleSentinelRequested: {
                        const nextSent = !Boolean(root.statusMeta.sentinelEnabled);
                        root.statusMeta = Object.assign({}, root.statusMeta, { sentinelEnabled: nextSent });
                        root.sendBridge({ toggle_sentinel: nextSent });
                    }
                    onCalibrateMicRequested: root.sendBridge({ calibrate_mic: true })
                    onOpenLassoRequested: {
                        root.controlCenterOpen = false;
                        root.inputOpen = false;
                        root.lassoActive = true;
                    }
                    onCancelItemRequested: (kind, id) => {
                        if (kind === "reminder") {
                            root.remindersList = root.remindersList.filter(r => r.id !== id);
                            root.sendBridge({ card_action: "dismiss", card_id: id, value: "reminder" });
                        } else {
                            root.removeJob(id);
                            root.sendBridge({ cancel_watcher: id });
                        }
                    }
                    onPeekShadowRequested: root.sendBridge({ peek_shadow: true })
                    onHoverChanged: hovered => { root.islandHovered = hovered; }
                }
            }
        }
    }
}
