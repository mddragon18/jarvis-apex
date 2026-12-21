"""Train a custom openWakeWord `hey_june.onnx` model on CPU with multi-accent neural TTS,
real-world mic augmentations, hard adversarial negatives, and speaker-disjoint validation.

Output: /home/md/.local/share/jarvis/models/wakeword/hey_june.onnx
Input tensor:  x.1   [1, 16, 96] float32 (exact match to openWakeWord / OpenWakeWordEngine.kt)
Output tensor: score [1, 1]      float32 (0..1 wake probability)
"""
from __future__ import annotations

import asyncio
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import edge_tts
import numpy as np
import onnxruntime as ort
from scipy import signal
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

WAKE_DIR = Path("/home/md/.local/share/jarvis/models/wakeword")
MEL_ONNX = WAKE_DIR / "melspectrogram.onnx"
EMB_ONNX = WAKE_DIR / "embedding_model.onnx"
OUT_ONNX = WAKE_DIR / "hey_june.onnx"
DATA_DIR = Path("/tmp/hey_june_data")
SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80 ms
MEL_WINDOW = 76
EMB_WINDOW = 16
EMB_DIM = 96

# 20 diverse English neural voices (Indian, US, UK, AU, CA — male & female).
# 16 used strictly for training, 4 held out strictly for unseen-speaker validation.
TRAIN_VOICES = [
    "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-AriaNeural",
    "en-US-AndrewNeural",
    "en-US-EmmaNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
    "en-GB-ThomasNeural",
    "en-AU-WilliamNeural",
    "en-AU-NatashaNeural",
    "en-CA-LiamNeural",
    "en-CA-ClaraNeural",
    "en-IE-ConnorNeural",
]

VAL_VOICES = [
    "en-US-BrianNeural",
    "en-US-AvaNeural",
    "en-GB-LibbyNeural",
    "en-IN-NeerjaExpressiveNeural",
]

# Fallback if a voice name isn't available on the user's region endpoint
POSITIVE_PHRASES = [
    "Hey June",
    "Hey June!",
    "Hey, June",
    "Hey June?",
    "Hey June.",
]

POSITIVE_LEAD_PHRASES = [
    "Hey June, pause music",
    "Hey June, what time is it",
    "Hey June, open terminal",
    "Hey June, stop",
]

HARD_NEGATIVES = [
    "Hey Jude",
    "Hey John",
    "Hey Jim",
    "Hey Jane",
    "Hey Julie",
    "Hey Jarvis",
    "Hey Google",
    "Hey Siri",
    "Hey you",
    "Hey dude",
    "Hey soon",
    "Hey moon",
    "Hey tune",
    "In June",
    "Last June",
    "Next June",
    "June",
    "Stay tuned",
    "Play a tune",
    "Hey man",
    "Hey mate",
    "Hey bro",
    "Good morning",
    "Hey there",
    "Hey team",
    "How are you",
]

SPEECH_NEGATIVES = [
    "Can you move this window over to the second workspace right now",
    "I think the meeting got pushed back to four thirty this afternoon",
    "Let me check my calendar before I confirm tomorrow morning",
    "Please turn the volume down a little bit while I take this call",
    "What is the weather looking like outside this evening",
    "I need to finish the build and push it before dinner",
    "Did you see that message from earlier today about the shipment",
    "Remember to bring the charger and headphones before leaving home",
    "The audio sounds pretty clear through the wireless earbuds",
    "Let's grab coffee after we wrap up this deployment",
    "Open the browser and search for the latest release notes",
    "Why is the fan spinning so loudly during compilation",
    "We should probably restart the service after editing that config file",
    "Nothing happened when I pressed the button the first time",
    "That looks much cleaner than the previous version we tested",
    "Could you remind me in twenty minutes to check the oven",
    "Actually never mind, I already figured it out myself",
    "Yes, go ahead and send that reply right away",
    "No thanks, I don't need anything else right now",
    "Wait a second, let me think about the best way to handle that",
    "Play something chill while I read through these notes",
    "The server latency looks great over the mesh network",
    "My phone battery is at seventy four percent right now",
    "Just got back inside and plugged the laptop into power",
    "What were we talking about five minutes ago",
    "Show me what is currently on the other screen",
    "I am stepping out for a quick walk around the block",
    "Mute the microphone until I come back to the desk",
    "Everything seems stable and running smoothly today",
    "Check if there are any urgent emails waiting in the inbox",
    "That joke was terrible, try a better one next time",
    "Zoom in slightly so I can read the bottom line",
    "Set a timer for ten minutes starting right now",
    "Tell me the score from last night's match",
    "Maybe we can try a different approach tomorrow morning",
    "Hold on, someone is knocking at the front door",
]

RATES = ["-10%", "+0%", "+10%"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def decode_to_pcm16_wav(mp3_path: Path, wav_path: Path) -> bool:
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(mp3_path),
            "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-sample_fmt", "s16",
            str(wav_path),
        ],
        capture_output=True,
    )
    return res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 1000


async def synth_one(sem: asyncio.Semaphore, text: str, voice: str, rate: str, wav_path: Path) -> bool:
    if wav_path.exists() and wav_path.stat().st_size > 1000:
        return True
    mp3_path = wav_path.with_suffix(".mp3")
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                await comm.save(str(mp3_path))
                if decode_to_pcm16_wav(mp3_path, wav_path):
                    try:
                        mp3_path.unlink()
                    except OSError:
                        pass
                    return True
            except Exception as exc:
                if attempt == 2:
                    print(f"[tts-skip] {voice} {rate} {text!r}: {exc}", flush=True)
                await asyncio.sleep(0.6 * (attempt + 1))
    try:
        if mp3_path.exists():
            mp3_path.unlink()
    except OSError:
        pass
    return False


async def generate_corpus() -> tuple[list[tuple[Path, str, str]], list[tuple[Path, str, str]]]:
    """Generate WAV clips; returns (train_items, val_items) where item = (wav_path, voice, label)."""
    pos_dir = DATA_DIR / "pos"
    hneg_dir = DATA_DIR / "hneg"
    sneg_dir = DATA_DIR / "sneg"
    for d in (pos_dir, hneg_dir, sneg_dir):
        d.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(10)
    jobs: list[tuple[asyncio.Task, Path, str, str, bool]] = []

    def _slug(s: str) -> str:
        return "".join(c.lower() if c.isalnum() else "_" for c in s).strip("_")[:48]

    all_voices = [(v, False) for v in TRAIN_VOICES] + [(v, True) for v in VAL_VOICES]
    for voice, is_val in all_voices:
        rates = RATES if not is_val else ["-8%", "+0%", "+8%"]
        # Positives
        for phrase in POSITIVE_PHRASES:
            for rate in rates:
                p = pos_dir / f"{voice}__{_slug(phrase)}__{rate.replace('%','')}.wav"
                jobs.append((asyncio.create_task(synth_one(sem, phrase, voice, rate, p)), p, voice, "pos", is_val))
        # One-breath lead positives ("Hey June, pause music")
        for phrase in (POSITIVE_LEAD_PHRASES if not is_val else POSITIVE_LEAD_PHRASES[:2]):
            p = pos_dir / f"{voice}__lead_{_slug(phrase)}.wav"
            jobs.append((asyncio.create_task(synth_one(sem, phrase, voice, "+0%", p)), p, voice, "pos_lead", is_val))
        # Hard negatives
        h_list = HARD_NEGATIVES if not is_val else HARD_NEGATIVES[:18]
        for phrase in h_list:
            p = hneg_dir / f"{voice}__{_slug(phrase)}.wav"
            jobs.append((asyncio.create_task(synth_one(sem, phrase, voice, "+0%", p)), p, voice, "hneg", is_val))
        # General speech negatives (subset per voice for speed & diversity)
        rng = random.Random(hash(voice) & 0xFFFF)
        s_list = rng.sample(SPEECH_NEGATIVES, 8 if not is_val else 6)
        for phrase in s_list:
            p = sneg_dir / f"{voice}__{_slug(phrase)}.wav"
            jobs.append((asyncio.create_task(synth_one(sem, phrase, voice, "+0%", p)), p, voice, "sneg", is_val))

    print(f"[corpus] Synthesizing {len(jobs)} clips across {len(all_voices)} voices...", flush=True)
    t0 = time.time()
    train_items: list[tuple[Path, str, str]] = []
    val_items: list[tuple[Path, str, str]] = []
    done = 0
    for task, path, voice, kind, is_val in jobs:
        ok = await task
        done += 1
        if done % 150 == 0 or done == len(jobs):
            print(f"[corpus] {done}/{len(jobs)} ({time.time() - t0:.1f}s)", flush=True)
        if ok:
            (val_items if is_val else train_items).append((path, voice, kind))
    return train_items, val_items


def load_pcm16_float(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="int16")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != SAMPLE_RATE:
        audio = signal.resample_poly(audio.astype(np.float32), SAMPLE_RATE, sr).astype(np.int16)
    return audio.astype(np.float32)


def trim_silence(x: np.ndarray, thresh_ratio: float = 0.03) -> np.ndarray:
    if len(x) == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak < 50.0:
        return x
    idx = np.where(np.abs(x) >= peak * thresh_ratio)[0]
    if len(idx) == 0:
        return x
    start = max(0, int(idx[0]) - 640)
    end = min(len(x), int(idx[-1]) + 640)
    return x[start:end]


def pink_noise(n: int) -> np.ndarray:
    white = np.random.randn(n).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    p = signal.lfilter(b, a, white).astype(np.float32)
    std = float(np.std(p)) + 1e-6
    return p / std


def augment_audio(x: np.ndarray, *, aggressive: bool = True) -> np.ndarray:
    y = x.copy()
    # Slight speed/pitch jitter
    if random.random() < (0.75 if aggressive else 0.5):
        speed = random.uniform(0.90, 1.12)
        new_len = max(1600, int(len(y) / speed))
        y = signal.resample(y, new_len).astype(np.float32)

    # Synthetic room reverb (far-field desk mic / indoor phone)
    if random.random() < 0.45:
        ir_len = random.randint(400, 1800)
        t = np.arange(ir_len, dtype=np.float32) / SAMPLE_RATE
        decay = random.uniform(12.0, 35.0)
        ir = np.random.randn(ir_len).astype(np.float32) * np.exp(-decay * t)
        ir[0] = 1.0
        ir /= (np.linalg.norm(ir) + 1e-6)
        wet = random.uniform(0.12, 0.35)
        y_rev = signal.fftconvolve(y, ir, mode="full")[: len(y)].astype(np.float32)
        y = (1.0 - wet) * y + wet * y_rev

    # Random mild low-pass EQ (muffled USB dongle / pocket phone)
    if random.random() < 0.40:
        cutoff = random.uniform(2800.0, 6200.0)
        sos = signal.butter(3, cutoff / (SAMPLE_RATE / 2), btype="low", output="sos")
        y = signal.sosfilt(sos, y).astype(np.float32)

    # Random loudness normalization (-28 to -4 dBFS peak)
    peak = float(np.max(np.abs(y)))
    if peak > 10.0:
        target_db = random.uniform(-26.0, -4.0)
        target_amp = 32767.0 * (10.0 ** (target_db / 20.0))
        y = y * (target_amp / peak)

    # Additive pink/white noise (6..30 dB SNR)
    if random.random() < 0.70:
        sig_rms = float(np.sqrt(np.mean(y * y))) + 1.0
        snr_db = random.uniform(6.0, 28.0)
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        n = pink_noise(len(y)) if random.random() < 0.65 else np.random.randn(len(y)).astype(np.float32)
        n = n / (float(np.std(n)) + 1e-6) * noise_rms
        y = y + n

    return np.clip(y, -32768.0, 32767.0).astype(np.float32)


def place_in_window(x: np.ndarray, *, target_len: int = 32000, align: str = "end") -> np.ndarray:
    """Embed utterance in a 2.0s clip (32000 samples) with natural silence/noise padding."""
    out = np.zeros(target_len, dtype=np.float32)
    if len(x) >= target_len:
        return x[:target_len] if align == "start" else x[-target_len:]
    if align == "end":
        jitter = random.randint(800, 3600)
        start = max(0, target_len - len(x) - jitter)
    elif align == "start":
        start = random.randint(800, 2800)
        start = min(start, target_len - len(x))
    else:
        start = random.randint(0, target_len - len(x))
    out[start : start + len(x)] = x
    return out


class OWWFeatureExtractor:
    """Bit-exact openWakeWord melspectrogram + speech embedding extractor (CPU ONNX)."""

    def __init__(self) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.mel_sess = ort.InferenceSession(str(MEL_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
        self.emb_sess = ort.InferenceSession(str(EMB_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
        self.mel_in = self.mel_sess.get_inputs()[0].name
        self.emb_in = self.emb_sess.get_inputs()[0].name

    def extract_all_windows(self, audio_f32: np.ndarray) -> np.ndarray:
        """Return array of shape [N, 16, 96] float32 sliding windows across audio_f32."""
        # Pad slightly so mel produces clean frames matching streaming
        n_frames = len(audio_f32) // FRAME_SAMPLES
        if n_frames < 1:
            return np.empty((0, EMB_WINDOW, EMB_DIM), dtype=np.float32)
        trimmed = audio_f32[: n_frames * FRAME_SAMPLES]
        mel_list = []
        for i in range(n_frames):
            chunk = trimmed[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES][None, :]
            m = self.mel_sess.run(None, {self.mel_in: chunk})[0]
            # m shape: (1, 1, 5, 32) -> (5, 32) with exact openWakeWord scaling
            m = np.squeeze(m)
            if m.ndim == 1:
                m = m[None, :]
            mel_list.append(m / 10.0 + 2.0)
        mel = np.concatenate(mel_list, axis=0)  # (T_mel, 32)
        if mel.shape[0] < MEL_WINDOW:
            return np.empty((0, EMB_WINDOW, EMB_DIM), dtype=np.float32)

        # Slide by 5 mel frames (matching 80ms streaming step) to compute embeddings
        emb_inputs = []
        for end in range(MEL_WINDOW, mel.shape[0] + 1, 5):
            win = mel[end - MEL_WINDOW : end, :]
            emb_inputs.append(win[:, :, None])
        if len(emb_inputs) < EMB_WINDOW:
            return np.empty((0, EMB_WINDOW, EMB_DIM), dtype=np.float32)
        batch = np.stack(emb_inputs, axis=0).astype(np.float32)  # (T_emb, 76, 32, 1)
        embs = self.emb_sess.run(None, {self.emb_in: batch})[0]
        embs = embs.reshape(-1, EMB_DIM)  # (T_emb, 96)

        windows = []
        for i in range(EMB_WINDOW, embs.shape[0] + 1):
            windows.append(embs[i - EMB_WINDOW : i, :])
        return np.stack(windows, axis=0).astype(np.float32)


class HeyJuneNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(EMB_WINDOW * EMB_DIM, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_features(
    items: list[tuple[Path, str, str]],
    ext: OWWFeatureExtractor,
    *,
    is_val: bool,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, str]]]:
    """Return (X, y, val_clips) where val_clips holds (audio_f32, kind) for streaming eval."""
    X_pos: list[np.ndarray] = []
    X_neg: list[np.ndarray] = []
    eval_clips: list[tuple[np.ndarray, str]] = []

    aug_pos = 1 if is_val else 6
    aug_hneg = 1 if is_val else 6
    aug_sneg = 1 if is_val else 2

    for idx, (path, _voice, kind) in enumerate(items):
        raw = trim_silence(load_pcm16_float(path))
        if len(raw) < 2400:
            continue

        if is_val:
            if kind == "pos":
                eval_clips.append((place_in_window(raw, target_len=44800, align="end"), "pos", path.name))
            elif kind == "hneg":
                eval_clips.append((place_in_window(raw, target_len=44800, align="end"), "hneg", path.name))
            elif kind == "sneg":
                eval_clips.append((raw, "sneg", path.name))

        if kind == "pos":
            for a in range(aug_pos):
                clip = raw if (is_val or a == 0) else augment_audio(raw, aggressive=True)
                # 2.8s (44800 samples = 35 frames -> >= 5 full [16, 96] embedding windows)
                padded = place_in_window(clip, target_len=44800, align="end")
                wins = ext.extract_all_windows(padded)
                if len(wins) >= 1:
                    # Last 1-2 windows peak cleanly on "Hey June"
                    X_pos.append(wins[-1:])
                    if len(wins) >= 3 and not is_val:
                        X_pos.append(wins[-2:-1])
                    # Teach model NOT to fire on earlier silence/onset ("Hey...")
                    if len(wins) >= 4 and not is_val:
                        X_neg.append(wins[:1])
        elif kind == "pos_lead":
            # "Hey June, pause music": wake phrase is at the start (~first 0.9s..1.1s)
            for a in range(1 if is_val else 2):
                clip = raw if (is_val or a == 0) else augment_audio(raw, aggressive=True)
                # Pad 1.5s before so embedding buffer fills cleanly before "Hey June"
                lead_pad = np.concatenate([np.zeros(24000, dtype=np.float32), clip])
                wins = ext.extract_all_windows(lead_pad)
                if len(wins) >= 2:
                    pick = min(len(wins) - 1, max(1, int(len(wins) * 0.35)))
                    X_pos.append(wins[pick : pick + 1])
                    if len(wins) >= 6:
                        # Trailing command ("pause music") is negative!
                        X_neg.append(wins[-1:])
        elif kind == "hneg":
            for a in range(aug_hneg):
                clip = raw if (is_val or a == 0) else augment_audio(raw, aggressive=True)
                padded = place_in_window(clip, target_len=44800, align="end")
                wins = ext.extract_all_windows(padded)
                if len(wins) >= 1:
                    X_neg.append(wins[-2:])
                    if len(wins) >= 4:
                        X_neg.append(wins[0:1])
        elif kind == "sneg":
            for a in range(aug_sneg):
                clip = raw if (is_val or a == 0) else augment_audio(raw, aggressive=True)
                wins = ext.extract_all_windows(clip)
                if len(wins) >= 1:
                    step = max(1, len(wins) // 4)
                    X_neg.append(wins[::step][:4])

        if (idx + 1) % 200 == 0:
            print(f"[feat] {'val' if is_val else 'train'} {idx + 1}/{len(items)}", flush=True)

    # Add synthetic silence, hum, white/pink/brown noise negatives
    n_noise = 20 if is_val else 90
    for _ in range(n_noise):
        n_len = 44800
        kind_n = random.choice(["silence", "pink", "white", "hum"])
        if kind_n == "silence":
            clip = np.random.randn(n_len).astype(np.float32) * random.uniform(0.5, 40.0)
        elif kind_n == "pink":
            clip = pink_noise(n_len) * random.uniform(80.0, 4500.0)
        elif kind_n == "white":
            clip = np.random.randn(n_len).astype(np.float32) * random.uniform(80.0, 3500.0)
        else:
            t = np.arange(n_len, dtype=np.float32) / SAMPLE_RATE
            freq = random.choice([50.0, 60.0, 100.0, 120.0])
            clip = np.sin(2 * np.pi * freq * t) * random.uniform(100.0, 2500.0)
            clip += pink_noise(n_len) * random.uniform(40.0, 800.0)
        wins = ext.extract_all_windows(np.clip(clip, -32768.0, 32767.0))
        if len(wins) >= 1:
            X_neg.append(wins[:: max(1, len(wins) // 2)][:2])
            if is_val and len(eval_clips) < 200:
                eval_clips.append((clip, "noise", "noise"))

    xp = np.concatenate(X_pos, axis=0) if X_pos else np.empty((0, EMB_WINDOW, EMB_DIM), dtype=np.float32)
    xn = np.concatenate(X_neg, axis=0) if X_neg else np.empty((0, EMB_WINDOW, EMB_DIM), dtype=np.float32)
    print(f"[feat] {'val' if is_val else 'train'} windows: pos={len(xp)}, neg={len(xn)}", flush=True)
    X = np.concatenate([xp, xn], axis=0)
    y = np.concatenate([np.ones(len(xp), dtype=np.float32), np.zeros(len(xn), dtype=np.float32)], axis=0)
    return X, y, eval_clips


def train_model(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> HeyJuneNet:
    model = HeyJuneNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=128, shuffle=True)

    Xt_va = torch.from_numpy(X_va)
    best_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in dl:
            opt.zero_grad()
            pred = model(bx).squeeze(1)
            # Asymmetric BCE: penalize false positives 5x harder than false negatives
            bce = -(by * torch.log(pred + 1e-6) + 5.0 * (1.0 - by) * torch.log(1.0 - pred + 1e-6))
            loss = bce.mean()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(bx)
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(Xt_va).squeeze(1).numpy()
        pos_mask = y_va == 1
        neg_mask = y_va == 0
        tpr = float((vp[pos_mask] >= 0.5).mean()) if pos_mask.any() else 0.0
        fpr = float((vp[neg_mask] >= 0.5).mean()) if neg_mask.any() else 0.0
        # Reward high TPR with very low FPR
        metric = tpr - 6.0 * fpr
        if metric > best_score and tpr >= 0.5:
            best_score = metric
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, 40, epochs):
            print(
                f"[train] ep={ep:02d}/{epochs} loss={total_loss/len(ds):.4f} "
                f"val_tpr={tpr:.3f} val_fpr={fpr:.4f} (best={best_score:.3f})",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def export_onnx(model: HeyJuneNet, out_path: Path) -> None:
    model.eval()
    dummy = torch.zeros(1, EMB_WINDOW, EMB_DIM, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use legacy exporter (dynamo=False) so weights stay in a single self-contained .onnx file
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["x.1"],
        output_names=["score"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[export] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)", flush=True)


def verify_streaming(onnx_path: Path, eval_clips: list[tuple[np.ndarray, str, str]], ext: OWWFeatureExtractor) -> tuple[float, float, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def max_score(clip: np.ndarray) -> float:
        wins = ext.extract_all_windows(clip)
        if len(wins) == 0:
            return 0.0
        best = 0.0
        for i in range(len(wins)):
            p = float(sess.run(None, {in_name: wins[i : i + 1]})[0][0][0])
            if p > best:
                best = p
        return best

    scored = [(max_score(clip), kind, name) for clip, kind, name in eval_clips]
    for thr in (0.35, 0.50, 0.65, 0.80):
        pos = [s for s, k, _ in scored if k == "pos"]
        hneg = [s for s, k, _ in scored if k == "hneg"]
        noise = [s for s, k, _ in scored if k == "noise"]
        ph = sum(s >= thr for s in pos)
        hh = sum(s >= thr for s in hneg)
        nh = sum(s >= thr for s in noise)
        print(
            f"[verify-ort] thr={thr:.2f}: "
            f"pos_TPR={ph}/{len(pos)} ({ph/max(1,len(pos)):.3f}) | "
            f"hard_neg_FPR={hh}/{len(hneg)} ({hh/max(1,len(hneg)):.3f}) | "
            f"noise_FPR={nh}/{len(noise)} ({nh/max(1,len(noise)):.3f})",
            flush=True,
        )
    fps = sorted([(s, n) for s, k, n in scored if k == "hneg" and s >= 0.5], reverse=True)
    if fps:
        print("[verify-ort] Hard-neg FPs @ 0.50:", [(round(s, 3), n) for s, n in fps[:8]], flush=True)
    pos = [s for s, k, _ in scored if k == "pos"]
    hneg = [s for s, k, _ in scored if k == "hneg"]
    noise = [s for s, k, _ in scored if k == "noise"]
    return (
        sum(s >= 0.5 for s in pos) / max(1, len(pos)),
        sum(s >= 0.5 for s in hneg) / max(1, len(hneg)),
        sum(s >= 0.5 for s in noise) / max(1, len(noise)),
    )


async def main() -> None:
    set_seed(42)
    t_all = time.time()
    train_items, val_items = await generate_corpus()
    print(f"[corpus] Ready: train={len(train_items)} val={len(val_items)}", flush=True)
    if len(train_items) < 50 or len(val_items) < 20:
        raise RuntimeError("Too few synthesized clips — check edge-tts connectivity.")

    ext = OWWFeatureExtractor()
    X_tr, y_tr, _ = build_features(train_items, ext, is_val=False)
    X_va, y_va, eval_clips = build_features(val_items, ext, is_val=True)

    model = train_model(X_tr, y_tr, X_va, y_va)
    export_onnx(model, OUT_ONNX)
    tpr, h_fpr, n_fpr = verify_streaming(OUT_ONNX, eval_clips, ext)
    print(f"[done] Total elapsed: {time.time() - t_all:.1f}s | TPR={tpr:.3f} hFPR={h_fpr:.3f} nFPR={n_fpr:.3f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
