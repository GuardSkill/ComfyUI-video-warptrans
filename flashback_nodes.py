"""
ComfyUI nodes for Multi-segment Beat-Synced Flashback Video Generator.

Nodes:
  FlashbackAutoSync   — automatic beat detection via librosa
  FlashbackManualSync — hardcoded time.md timing (precise for specific music)

Both nodes:
  INPUT : ori1..4, edit1..4 (IMAGE), audio (AUDIO from Load Audio node)
  OUTPUT: frames (IMAGE tensor T×H×W×C float32 [0,1]) — feed to VHS_VideoCombine at 30fps

GPU acceleration:
  - Optical flow: CPU Farneback at half-res (runs 10×, not the bottleneck)
  - Frame rendering: F.grid_sample on GPU replaces cv2.remap
  - Hold frames: pure GPU tensor slicing
  - Glitch: CPU only when triggered (~25% of hold_orig frames)
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from flashback import apply_glitch, ease_inout
from flashback_multi import (
    build_full_timeline,
    build_manual_timeline,
    find_event,
)

import comfy.utils

try:
    import cv2
except ImportError:
    raise ImportError("pip install opencv-python-headless")

try:
    import librosa
except ImportError:
    raise ImportError("pip install librosa")


# ════════════════════════════════════════════════════════════════════
# image helpers
# ════════════════════════════════════════════════════════════════════

def _tensor_to_np(t: torch.Tensor) -> np.ndarray:
    """(H, W, C) float32 [0,1] → uint8 (H, W, C) RGB"""
    return (t.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def _resize_np(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    if arr.shape[1] == w and arr.shape[0] == h:
        return arr
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LANCZOS4)


def _np_to_chw(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 (H,W,C) → float32 (1,C,H,W) on device"""
    t = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    return t.to(device)


# ════════════════════════════════════════════════════════════════════
# optical flow (CPU, half-res)
# ════════════════════════════════════════════════════════════════════

def _compute_flow_fast(orig_rgb: np.ndarray, edit_rgb: np.ndarray,
                        flow_scale: float = 0.5) -> np.ndarray:
    H, W = orig_rgb.shape[:2]
    sH, sW = max(1, int(H * flow_scale)), max(1, int(W * flow_scale))
    orig_s = cv2.resize(orig_rgb, (sW, sH), interpolation=cv2.INTER_AREA)
    edit_s = cv2.resize(edit_rgb, (sW, sH), interpolation=cv2.INTER_AREA)
    og = cv2.cvtColor(orig_s, cv2.COLOR_RGB2GRAY)
    eg = cv2.cvtColor(edit_s, cv2.COLOR_RGB2GRAY)
    flow_small = cv2.calcOpticalFlowFarneback(
        og, eg, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2,
        flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN,
    )
    flow_up = cv2.resize(flow_small, (W, H), interpolation=cv2.INTER_LINEAR)
    flow_up /= flow_scale
    flow_up[:, :, 0] = cv2.GaussianBlur(flow_up[:, :, 0], (9, 9), 0)
    flow_up[:, :, 1] = cv2.GaussianBlur(flow_up[:, :, 1], (9, 9), 0)
    return flow_up


# ════════════════════════════════════════════════════════════════════
# GPU warp via F.grid_sample
# ════════════════════════════════════════════════════════════════════

def _make_base_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
    """Normalized identity sampling grid (1, H, W, 2) for F.grid_sample."""
    ys = torch.linspace(-1.0, 1.0, H, device=device)
    xs = torch.linspace(-1.0, 1.0, W, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1, H, W, 2)


def _flow_to_grids(flow_t: torch.Tensor, t: float,
                   H: int, W: int, base_grid: torch.Tensor):
    """
    flow_t : (H, W, 2) pixels [dx, dy]
    Returns (grid_fwd, grid_bwd) each (1, H, W, 2) normalized, clamped to [-1,1].
    Matches make_remap() convention:
      fwd samples src at (xx + dx*t,  yy + dy*t)
      bwd samples dst at (xx - dx*(1-t), yy - dy*(1-t))
    """
    dx = flow_t[:, :, 0]   # (H, W)
    dy = flow_t[:, :, 1]
    # pixel offset → normalized offset
    nx = dx * (2.0 / (W - 1))
    ny = dy * (2.0 / (H - 1))
    delta = torch.stack([nx, ny], dim=-1).unsqueeze(0)   # (1, H, W, 2)
    grid_fwd = (base_grid + delta *  t      ).clamp(-1, 1)
    grid_bwd = (base_grid - delta * (1 - t) ).clamp(-1, 1)
    return grid_fwd, grid_bwd


def _warp_gpu(src_t: torch.Tensor, dst_t: torch.Tensor,
              flow_t: torch.Tensor, progress: float,
              base_grid: torch.Tensor, mb: int = 5) -> torch.Tensor:
    """
    GPU warp with Gaussian motion blur.
    src_t / dst_t : (1, C, H, W) float32
    Returns        : (1, C, H, W) float32
    """
    H, W = src_t.shape[2], src_t.shape[3]

    if mb <= 1:
        gf, gb = _flow_to_grids(flow_t, progress, H, W, base_grid)
        ws = F.grid_sample(src_t, gf, mode='bilinear', align_corners=True, padding_mode='border')
        wd = F.grid_sample(dst_t, gb, mode='bilinear', align_corners=True, padding_mode='border')
        return ws * (1 - progress) + wd * progress

    half = 0.22
    t_steps = [float(np.clip(progress + (i / (mb - 1) - 0.5) * 2 * half, 0, 1))
               for i in range(mb)]
    gw = [math.exp(-4 * (i / (mb - 1) - 0.5) ** 2) for i in range(mb)]
    gw_sum = sum(gw)

    out = torch.zeros_like(src_t)
    for t_step, w in zip(t_steps, gw):
        w = w / gw_sum
        gf, gb = _flow_to_grids(flow_t, t_step, H, W, base_grid)
        ws = F.grid_sample(src_t, gf, mode='bilinear', align_corners=True, padding_mode='border')
        wd = F.grid_sample(dst_t, gb, mode='bilinear', align_corners=True, padding_mode='border')
        out += (ws * (1 - t_step) + wd * t_step) * w
    return out


# ════════════════════════════════════════════════════════════════════
# audio
# ════════════════════════════════════════════════════════════════════

def _audio_to_mono_np(audio: dict) -> tuple:
    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])
    y = waveform[0].mean(dim=0).cpu().numpy().astype(np.float32)
    return y, sr, len(y) / sr


def _detect_onsets_from_array(y, sr, n_segments, delta, min_gap=0.08):
    audio_duration = len(y) / sr
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=256,
        backtrack=True,
        pre_max=3, post_max=3, pre_avg=5, post_avg=5,
        delta=delta, wait=int(min_gap * sr / 256),
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=256)
    seg_dur = audio_duration / n_segments
    onsets_per_seg = []
    for i in range(n_segments):
        s, e = i * seg_dur, (i + 1) * seg_dur
        onsets_per_seg.append(onset_times[(onset_times >= s) & (onset_times < e)].tolist())
    print(f"[Flashback] 时长: {audio_duration:.2f}s  |  共 {len(onset_times)} 个 onset")
    for i, ons in enumerate(onsets_per_seg):
        print(f"  段{i+1}: {[round(t,3) for t in ons]}")
    return onsets_per_seg, audio_duration


# ════════════════════════════════════════════════════════════════════
# glitch helpers (CPU)
# ════════════════════════════════════════════════════════════════════

def _seeded_uniform(seed: int) -> float:
    s = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
    return (s & 0x7FFFFFFF) / 0x7FFFFFFF


# ════════════════════════════════════════════════════════════════════
# sections builder (CPU flows → GPU tensors)
# ════════════════════════════════════════════════════════════════════

def _unpack_named_images(ori1, edit1, ori2, edit2, ori3, edit3, ori4, edit4,
                          width: int, height: int):
    raw = [ori1, edit1, ori2, edit2, ori3, edit3, ori4, edit4]
    np_imgs = [_tensor_to_np(t[0]) for t in raw]
    return [(np_imgs[i * 2], np_imgs[i * 2 + 1]) for i in range(4)]


def _build_sections(image_pairs: list, width: int, height: int,
                     flow_scale: float = 0.5, device: torch.device = None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    n = len(image_pairs)
    pbar = comfy.utils.ProgressBar(n + (n - 1) * 2)

    sections = []
    for orig_np, edit_np in image_pairs:
        orig = _resize_np(orig_np, width, height)
        edit = _resize_np(edit_np, width, height)
        flow_oe = _compute_flow_fast(orig, edit, flow_scale)
        sections.append({
            # CPU numpy (for glitch fallback)
            'orig': orig,
            'edit': edit,
            # GPU tensors (1, C, H, W)
            'orig_t': _np_to_chw(orig, device),
            'edit_t': _np_to_chw(edit, device),
            # GPU flow tensors (H, W, 2)
            'flow_oe_t':      torch.from_numpy(flow_oe).to(device),
            'inter_flow_t':    None,
            'inter_flow_oe_t': None,
            # keep numpy flows for compatibility with flashback_multi render_frame
            'orig_f': orig.astype(np.float32),
            'edit_f': edit.astype(np.float32),
            'flow_oe': flow_oe,
            'inter_flow': None,
            'inter_flow_oe': None,
        })
        pbar.update(1)

    for i in range(n - 1):
        f1 = _compute_flow_fast(sections[i]['edit'],  sections[i + 1]['orig'], flow_scale)
        sections[i]['inter_flow']    = f1
        sections[i]['inter_flow_t']  = torch.from_numpy(f1).to(device)
        pbar.update(1)
        f2 = _compute_flow_fast(sections[i]['orig'],  sections[i + 1]['edit'], flow_scale)
        sections[i]['inter_flow_oe']   = f2
        sections[i]['inter_flow_oe_t'] = torch.from_numpy(f2).to(device)
        pbar.update(1)

    return sections, device


# ════════════════════════════════════════════════════════════════════
# GPU render loop
# ════════════════════════════════════════════════════════════════════

def _render_all_frames_gpu(events, sections, audio_duration, fps,
                            glitch_intensity, glitch_prob, glitch_hold_strength,
                            device):
    total  = int(audio_duration * fps) + 1
    H, W   = sections[0]['orig'].shape[:2]
    base_grid = _make_base_grid(H, W, device)

    # pre-allocate output on CPU
    out  = torch.empty((total, H, W, 3), dtype=torch.float32)
    pbar = comfy.utils.ProgressBar(total)

    for i in range(total):
        t     = i / fps
        ev    = find_event(events, t)
        etype = ev['type']
        dur   = max(1e-6, ev['end'] - ev['start'])
        prog  = min(1.0, max(0.0, (t - ev['start']) / dur))
        fseed = int(t * 1000) & 0xFFFFFF
        sec   = ev.get('sec', ev.get('from_sec', 0))
        s     = sections[sec]

        if etype == 'hold_orig':
            frame_t = s['orig_t']           # (1, C, H, W)
            # built-in glitch (start/end of segment)
            gs = 0.0
            glitch_flag = ev.get('glitch', 'none')
            if glitch_flag == 'start': gs = max(0.0, 1 - prog / 0.4) * glitch_intensity
            if glitch_flag == 'end':   gs = max(0.0, (prog - 0.6) / 0.4) * glitch_intensity
            # random subtle glitch on holds
            if gs < 0.05 and glitch_prob > 0 and glitch_hold_strength > 0:
                if _seeded_uniform(fseed ^ 0xA5A5A5) < glitch_prob:
                    gs = glitch_intensity * glitch_hold_strength
            if gs > 0.05:
                # glitch is a CPU numpy op; brief round-trip
                arr = frame_t[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                arr = apply_glitch(arr, gs, fseed ^ 0x12345)
                out[i] = torch.from_numpy(arr.astype(np.float32) / 255.0)
            else:
                out[i] = frame_t[0].permute(1, 2, 0).cpu() / 255.0

        elif etype == 'hold_edit':
            frame_t = s['edit_t']
            gs = 0.0
            if ev.get('glitch') == 'end': gs = max(0.0, (prog - 0.6) / 0.4) * glitch_intensity
            if gs > 0.05:
                arr = frame_t[0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                arr = apply_glitch(arr, gs, fseed)
                out[i] = torch.from_numpy(arr.astype(np.float32) / 255.0)
            else:
                out[i] = frame_t[0].permute(1, 2, 0).cpu() / 255.0

        elif etype == 'to_edit':
            eased = ease_inout(prog)
            mb    = 5 if 0.12 < prog < 0.88 else 1
            w = _warp_gpu(s['orig_t'], s['edit_t'], s['flow_oe_t'], eased, base_grid, mb)
            out[i] = w[0].permute(1, 2, 0).clamp(0, 255).cpu() / 255.0

        elif etype == 'to_orig':
            eased    = ease_inout(prog)
            mb       = 5 if 0.12 < prog < 0.88 else 1
            flow_eo  = -s['flow_oe_t']
            w = _warp_gpu(s['edit_t'], s['orig_t'], flow_eo, eased, base_grid, mb)
            out[i] = w[0].permute(1, 2, 0).clamp(0, 255).cpu() / 255.0

        elif etype == 'inter_trans':
            from_sec   = ev['from_sec']
            to_sec     = ev['to_sec']
            from_state = ev.get('from_state', 'edit')
            to_state   = ev.get('to_state',   'orig')
            sf = sections[from_sec]
            st = sections[to_sec]
            src_t = sf['edit_t'] if from_state == 'edit' else sf['orig_t']
            dst_t = st['edit_t'] if to_state   == 'edit' else st['orig_t']
            if from_state == 'orig' and to_state == 'edit':
                flow_t = sf['inter_flow_oe_t'] if sf['inter_flow_oe_t'] is not None else sf['flow_oe_t']
            else:
                flow_t = sf['inter_flow_t']    if sf['inter_flow_t']    is not None else sf['flow_oe_t']
            eased = ease_inout(prog)
            mb    = 3 if 0.15 < prog < 0.85 else 1
            w = _warp_gpu(src_t, dst_t, flow_t, eased, base_grid, mb)
            out[i] = w[0].permute(1, 2, 0).clamp(0, 255).cpu() / 255.0

        else:
            out[i] = s['orig_t'][0].permute(1, 2, 0).cpu() / 255.0

        pbar.update(1)

    return out


# ════════════════════════════════════════════════════════════════════
# Node 1: FlashbackAutoSync
# ════════════════════════════════════════════════════════════════════

class FlashbackAutoSync:
    """Beat-synced flashback — auto onset detection via librosa."""

    CATEGORY = "video-dada"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ori1":  ("IMAGE",),
                "edit1": ("IMAGE",),
                "ori2":  ("IMAGE",),
                "edit2": ("IMAGE",),
                "ori3":  ("IMAGE",),
                "edit3": ("IMAGE",),
                "ori4":  ("IMAGE",),
                "edit4": ("IMAGE",),
                "audio": ("AUDIO",),
            },
            "optional": {
                "fps":                  ("INT",   {"default": 30,   "min": 1,    "max": 120}),
                "width":                ("INT",   {"default": 1080, "min": 64,   "max": 4096}),
                "height":               ("INT",   {"default": 1080, "min": 64,   "max": 4096}),
                "glitch_intensity":     ("FLOAT", {"default": 8.0,  "min": 0.0,  "max": 30.0, "step": 0.5}),
                "trans_dur":            ("FLOAT", {"default": 0.12, "min": 0.04, "max": 0.5,  "step": 0.01}),
                "inter_trans_dur":      ("FLOAT", {"default": 0.35, "min": 0.05, "max": 1.0,  "step": 0.05}),
                "onset_delta":          ("FLOAT", {"default": 0.08, "min": 0.01, "max": 0.5,  "step": 0.01}),
                "glitch_prob":          ("FLOAT", {"default": 0.25, "min": 0.0,  "max": 1.0,  "step": 0.05}),
                "glitch_hold_strength": ("FLOAT", {"default": 0.35, "min": 0.0,  "max": 1.0,  "step": 0.05}),
            },
        }

    def run(self, ori1, edit1, ori2, edit2, ori3, edit3, ori4, edit4, audio,
            fps=30, width=1080, height=1080,
            glitch_intensity=8.0, trans_dur=0.12, inter_trans_dur=0.35,
            onset_delta=0.08, glitch_prob=0.25, glitch_hold_strength=0.35):

        y, sr, audio_duration = _audio_to_mono_np(audio)
        onsets_per_seg, _ = _detect_onsets_from_array(y, sr, n_segments=4, delta=onset_delta)

        pairs = _unpack_named_images(ori1, edit1, ori2, edit2, ori3, edit3, ori4, edit4, width, height)
        sections, device = _build_sections(pairs, width, height)
        events = build_full_timeline(onsets_per_seg, audio_duration, trans_dur, inter_trans_dur)

        frames = _render_all_frames_gpu(events, sections, audio_duration, fps,
                                        glitch_intensity, glitch_prob, glitch_hold_strength, device)
        return (frames,)


# ════════════════════════════════════════════════════════════════════
# Node 2: FlashbackManualSync
# ════════════════════════════════════════════════════════════════════

class FlashbackManualSync:
    """Beat-synced flashback — hardcoded time.md timing."""

    CATEGORY = "video-dada"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ori1":  ("IMAGE",),
                "edit1": ("IMAGE",),
                "ori2":  ("IMAGE",),
                "edit2": ("IMAGE",),
                "ori3":  ("IMAGE",),
                "edit3": ("IMAGE",),
                "ori4":  ("IMAGE",),
                "edit4": ("IMAGE",),
                "audio": ("AUDIO",),
            },
            "optional": {
                "fps":                  ("INT",   {"default": 30,   "min": 1,    "max": 120}),
                "width":                ("INT",   {"default": 1080, "min": 64,   "max": 4096}),
                "height":               ("INT",   {"default": 1080, "min": 64,   "max": 4096}),
                "glitch_intensity":     ("FLOAT", {"default": 8.0,  "min": 0.0,  "max": 30.0, "step": 0.5}),
                "glitch_prob":          ("FLOAT", {"default": 0.25, "min": 0.0,  "max": 1.0,  "step": 0.05}),
                "glitch_hold_strength": ("FLOAT", {"default": 0.35, "min": 0.0,  "max": 1.0,  "step": 0.05}),
            },
        }

    def run(self, ori1, edit1, ori2, edit2, ori3, edit3, ori4, edit4, audio,
            fps=30, width=1080, height=1080,
            glitch_intensity=8.0, glitch_prob=0.25, glitch_hold_strength=0.35):

        _, _, audio_duration = _audio_to_mono_np(audio)

        pairs = _unpack_named_images(ori1, edit1, ori2, edit2, ori3, edit3, ori4, edit4, width, height)
        sections, device = _build_sections(pairs, width, height)
        events = build_manual_timeline(audio_duration)

        frames = _render_all_frames_gpu(events, sections, audio_duration, fps,
                                        glitch_intensity, glitch_prob, glitch_hold_strength, device)
        return (frames,)


# ════════════════════════════════════════════════════════════════════
# ComfyUI registration
# ════════════════════════════════════════════════════════════════════

NODE_CLASS_MAPPINGS = {
    "FlashbackAutoSync":   FlashbackAutoSync,
    "FlashbackManualSync": FlashbackManualSync,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashbackAutoSync":   "Flashback Auto Sync",
    "FlashbackManualSync": "Flashback Manual Sync",
}
