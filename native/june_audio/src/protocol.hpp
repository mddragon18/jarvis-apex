#pragma once

#include <cstdint>
#include <cstring>

namespace june {

// Binary-framed UNIX socket protocol between `june-audio` (C++20) and `jarvis_voice` (Python).
// Every packet starts with an 8-byte little-endian header:
//   uint8_t  type;
//   uint8_t  flags;
//   uint16_t channel_id;  // 0 = local desktop, >=1 = remote Android phone session
//   uint32_t payload_len;
struct __attribute__((packed)) FrameHeader {
    uint8_t  type;
    uint8_t  flags;
    uint16_t channel_id;
    uint32_t payload_len;
};
static_assert(sizeof(FrameHeader) == 8, "FrameHeader must be 8 bytes");

enum class MsgType : uint8_t {
    // Commands: Python brain -> C++ june-audio
    CMD_SET_STATE        = 0x01,  // payload: [u8 state, u32 followup_ms]
    CMD_FORCE_CAPTURE    = 0x02,  // payload: []
    CMD_DISMISS          = 0x03,  // payload: []
    CMD_PLAY_PCM24       = 0x04,  // payload: int16_t[] @ 24 kHz mono
    CMD_ABORT_PLAYBACK   = 0x05,  // payload: [u16 fade_ms]
    CMD_SET_CAPTURE_NODE = 0x06,  // payload: [u8 has_external_aec, char node_name[]]
    CMD_PHONE_START      = 0x07,  // channel_id >= 1, payload: [u8 in_followup]
    CMD_PHONE_PCM16      = 0x08,  // channel_id >= 1, payload: int16_t[] @ 16 kHz mono
    CMD_PHONE_END        = 0x09,  // channel_id >= 1, payload: []
    CMD_PHONE_CANCEL     = 0x0A,  // channel_id >= 1, payload: []
    CMD_SNAPSHOT_AMBIENT = 0x0B,  // payload: [u32 seconds]
    CMD_PING             = 0x0C,  // payload: []

    // Events: C++ june-audio -> Python brain
    EVT_WAKE             = 0x81,  // payload: WakeEventPayload
    EVT_AUDIO_FRAME      = 0x82,  // payload: int16_t[] @ 16 kHz mono (pre-amped)
    EVT_TURN_COMPLETE    = 0x83,  // payload: TurnCompleteHeader + UTF-8 reason
    EVT_BARGE_IN         = 0x84,  // payload: BargeInPayload
    EVT_WAVEFORM         = 0x85,  // payload: [float level]
    EVT_PLAYBACK_IDLE    = 0x86,  // payload: []
    EVT_AMBIENT_DUMP     = 0x87,  // payload: int16_t[] @ 16 kHz mono
    EVT_PONG             = 0x88,  // payload: UTF-8 JSON metrics
    EVT_CAPTURE_ABORTED  = 0x89,  // payload: UTF-8 reason
};

enum class DeviceState : uint8_t {
    IDLE        = 0,
    LISTENING   = 1,
    PROCESSING  = 2,
    SPEAKING    = 3,
    FOLLOWUP    = 4,
    REMOTE_BUSY = 5,
};

struct __attribute__((packed)) SetStatePayload {
    uint8_t  state;
    uint32_t followup_ms;
};

struct __attribute__((packed)) WakeEventPayload {
    float   score;
    float   raw_db;
    uint8_t forced;
    uint8_t followup;
};

struct __attribute__((packed)) TurnCompleteHeader {
    float   voiced_ms;
    float   smart_turn_prob;
    float   smart_turn_ms;
    uint8_t forced;
    uint8_t followup;
};

struct __attribute__((packed)) BargeInPayload {
    float raw_db;
    float vad_conf;
};

}  // namespace june
