#!/usr/bin/env python3
"""
Multi-segment Beat-Synced Flashback Video Generator

每段结构（由音乐节拍自动驱动，bass + 五哒模型）：
  "bass"出现 → hold orig
  → 哒1 warp to edit（固定时长）→ hold edit
  → 哒2 warp to orig（固定时长）→ hold orig
  → 哒3 warp to edit（固定时长）→ hold edit
  → 哒4 warp to orig（固定时长）→ hold orig
  → 哒5 warp to edit（固定时长）→ hold edit（STAY）
  → 等下一个 "bass" 前做光流过渡到下一段的 orig

Usage:
  python flashback_multi.py \\
    --pairs orig1.jpg edit1.jpg orig2.jpg edit2.jpg orig3.jpg edit3.jpg orig4.jpg edit4.jpg \\
    --audio music.mp3 --output output/video.mp4 \\
    [--width 1080] [--height 1080] [--fps 30] [--preview-beats]

Requirements:
  pip install opencv-python-headless librosa
"""

import os, sys, math, subprocess, shutil
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    print("ERROR: pip install opencv-python-headless"); sys.exit(1)

try:
    import librosa
except ImportError:
    print("ERROR: pip install librosa"); sys.exit(1)

# ─── 从 flashback.py 导入核心函数
sys.path.insert(0, str(Path(__file__).parent))
from flashback import load_cover, compute_flow, warp_frame, apply_glitch, ease_inout


# ════════════════ 节拍检测 ════════════════

def detect_onsets(audio_path: str, n_segments: int = 4, delta: float = 0.08,
                  min_gap: float = 0.08):
    """
    检测音频 onset，按 n_segments 等分返回每段的 onset 列表。
    返回: (onsets_per_seg: list[list[float]], audio_duration: float)
    """
    print("加载音频并检测节拍 ...")
    y, sr = librosa.load(audio_path, mono=True)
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
        seg_on = onset_times[(onset_times >= s) & (onset_times < e)].tolist()
        onsets_per_seg.append(seg_on)

    print(f"  时长: {audio_duration:.2f}s  |  共 {len(onset_times)} 个 onset")
    for i, ons in enumerate(onsets_per_seg):
        print(f"  段{i+1}: {[round(t,3) for t in ons]}")

    return onsets_per_seg, audio_duration


# ════════════════ 时间轴构建 ════════════════

def _ensure_5_das(onset_times: list, bass_time: float,
                   next_bass, audio_end: float) -> list:
    """
    从 onset_times（bass 之后的点）中取 5 个"哒"触发时间。
    若不足 5 个则按等步长补全。
    """
    available = [t for t in onset_times if t > bass_time + 0.4]
    window_end = (next_bass if next_bass is not None else audio_end)

    if len(available) >= 5:
        return available[:5]

    n = len(available)
    if n == 0:
        step = (window_end - bass_time) / 6
        return [bass_time + step * (i + 1) for i in range(5)]

    # 估计步长
    if n >= 2:
        step = (available[-1] - available[0]) / (n - 1)
    else:
        step = max(0.25, (window_end - available[0]) / 5)

    result = list(available)
    while len(result) < 5:
        nxt = result[-1] + step
        remaining = 5 - len(result)
        if nxt >= window_end - 0.05 * remaining:
            # 把剩余等分到 [result[-1], window_end-0.1]
            gap = (window_end - 0.1 - result[-1]) / (remaining + 1)
            for j in range(1, remaining + 1):
                result.append(result[-1 - j + 1] + gap * j)
                if len(result) >= 5:
                    break
            break
        result.append(nxt)

    return result[:5]


def build_segment_events(seg_idx: int, onset_times: list,
                          next_bass, audio_end: float,
                          trans_dur: float = 0.12,
                          inter_trans_dur: float = 0.35) -> list:
    """
    为一个段生成事件列表（状态机，无间隙无重叠）。
    结构（bass + 五哒模型）：
      hold_orig(bass→da1) → to_edit(da1,固定trans_dur) → hold_edit(→da2)
      → to_orig(da2) → hold_orig(→da3) → to_edit(da3) → hold_edit(→da4)
      → to_orig(da4) → hold_orig(→da5) → to_edit(da5) → hold_edit → inter_trans

    若两个哒之间的间距 < trans_dur，warp 从当前位置立即开始（不产生重叠）。
    """
    events = []
    bass_time = onset_times[0] if onset_times else (seg_idx * audio_end / 4)

    # ── 5 个哒触发点
    das = _ensure_5_das(onset_times, bass_time, next_bass, audio_end)

    # 交替 hold 类型：开始在 orig，每次 warp 切换
    # da1,3,5 → to_edit；da2,4 → to_orig
    warp_types  = ['to_edit', 'to_orig', 'to_edit', 'to_orig', 'to_edit']
    hold_before = ['hold_orig', 'hold_edit', 'hold_orig', 'hold_edit', 'hold_orig']

    cur = bass_time  # 当前时间指针

    for i, da_t in enumerate(das):
        # 若 da 在当前位置之前（上一个 warp 还未结束），则立即开始 warp
        warp_start = max(da_t, cur)

        # hold before warp（若有空隙）
        if warp_start > cur + 1e-4:
            events.append({'type': hold_before[i], 'sec': seg_idx,
                           'glitch': 'none', 'start': cur, 'end': warp_start})

        # warp（固定 trans_dur）
        events.append({'type': warp_types[i], 'sec': seg_idx,
                       'start': warp_start, 'end': warp_start + trans_dur})
        cur = warp_start + trans_dur

    # hold edit → 段间过渡
    if next_bass is not None:
        inter_start = max(cur, next_bass - inter_trans_dur)
        if inter_start > cur + 1e-4:
            events.append({'type': 'hold_edit', 'sec': seg_idx,
                           'glitch': 'none', 'start': cur, 'end': inter_start})
        events.append({'type': 'inter_trans',
                       'from_sec': seg_idx, 'to_sec': seg_idx + 1,
                       'start': inter_start, 'end': next_bass})
    else:
        # 最后一段：hold edit 到结尾，尾部加 glitch
        if audio_end > cur + 1e-4:
            events.append({'type': 'hold_edit', 'sec': seg_idx,
                           'glitch': 'end', 'start': cur, 'end': audio_end})

    return events


def build_full_timeline(onsets_per_seg: list, audio_duration: float,
                         trans_dur: float = 0.12,
                         inter_trans_dur: float = 0.35) -> list:
    """
    组合所有段的事件，加上文件最开头到第一个 bass 的 hold。
    """
    n = len(onsets_per_seg)
    bass_times = [(ons[0] if ons else i * audio_duration / n)
                  for i, ons in enumerate(onsets_per_seg)]

    all_events = []

    # 最开头到第一个 bass 的静止帧
    if bass_times[0] > 0.01:
        all_events.append({'type': 'hold_orig', 'sec': 0, 'glitch': 'start',
                            'start': 0.0, 'end': bass_times[0]})

    for i, ons in enumerate(onsets_per_seg):
        next_bass = bass_times[i + 1] if i + 1 < n else None
        seg_events = build_segment_events(
            i, ons, next_bass, audio_duration, trans_dur, inter_trans_dur)
        all_events.extend(seg_events)

    # 排序（保险）
    all_events.sort(key=lambda e: e['start'])
    return all_events


# ════════════════ 手动时间轴（严格按 time.md 时间码）════════════════

def _tc(h: int, m: int, s: int, f: int) -> float:
    """HH:MM:SS:FF (30fps) → 秒"""
    return h * 3600 + m * 60 + s + f / 30.0


def build_manual_timeline(audio_duration: float) -> list:
    """
    根据 time.md 精确时间码构建事件列表。
    前3段严格对应观测时间码，第4段以 10帧/哒 节奏推算。

    段间过渡方向：
      段0→段1: edit1 → ori2  (from_state=edit,  to_state=orig)
      段1→段2: ori2  → edit3 (from_state=orig,  to_state=edit)
      段2→段3: edit3 → ori4  (from_state=edit,  to_state=orig)
    """
    tc = _tc
    ev = []  # 事件列表

    def ho(sec, s, e, g='none'):  # hold_orig
        ev.append({'type': 'hold_orig', 'sec': sec, 'glitch': g, 'start': s, 'end': e})

    def he(sec, s, e, g='none'):  # hold_edit
        ev.append({'type': 'hold_edit', 'sec': sec, 'glitch': g, 'start': s, 'end': e})

    def te(sec, s, e):   # to_edit
        ev.append({'type': 'to_edit', 'sec': sec, 'start': s, 'end': e})

    def to_(sec, s, e):  # to_orig
        ev.append({'type': 'to_orig', 'sec': sec, 'start': s, 'end': e})

    def it(fs, ts, s, e, from_state='edit', to_state='orig'):  # inter_trans
        ev.append({'type': 'inter_trans', 'from_sec': fs, 'to_sec': ts,
                   'from_state': from_state, 'to_state': to_state,
                   'start': s, 'end': e})

    # ── 段0 ──────────────────────────────────
    ho(0, 0.0,           tc(0,0,0,21), 'start')
    te(0, tc(0,0,0,21),  tc(0,0,0,26))
    he(0, tc(0,0,0,26),  tc(0,0,1,1))
    to_(0, tc(0,0,1,1),  tc(0,0,1,6))
    ho(0, tc(0,0,1,6),   tc(0,0,1,10))
    te(0, tc(0,0,1,10),  tc(0,0,1,14))
    he(0, tc(0,0,1,14),  tc(0,0,1,20))
    to_(0, tc(0,0,1,20), tc(0,0,1,24))
    ho(0, tc(0,0,1,24),  tc(0,0,1,27))
    te(0, tc(0,0,1,27),  tc(0,0,2,1))
    he(0, tc(0,0,2,1),   tc(0,0,2,17))
    it(0, 1, tc(0,0,2,17), tc(0,0,2,21), 'edit', 'orig')

    # ── 段1（从 ori2 开始）──────────────────
    ho(1, tc(0,0,2,21),  tc(0,0,3,4))
    te(1, tc(0,0,3,4),   tc(0,0,3,8))
    he(1, tc(0,0,3,8),   tc(0,0,3,14))
    to_(1, tc(0,0,3,14), tc(0,0,3,18))
    ho(1, tc(0,0,3,18),  tc(0,0,3,23))
    te(1, tc(0,0,3,23),  tc(0,0,3,27))
    he(1, tc(0,0,3,27),  tc(0,0,4,2))
    to_(1, tc(0,0,4,2),  tc(0,0,4,6))
    ho(1, tc(0,0,4,6),   tc(0,0,4,11))
    te(1, tc(0,0,4,11),  tc(0,0,4,15))
    he(1, tc(0,0,4,15),  tc(0,0,5,1))
    to_(1, tc(0,0,5,1),  tc(0,0,5,5))     # 第6次（回 ori2）
    ho(1, tc(0,0,5,5),   tc(0,0,5,18))
    it(1, 2, tc(0,0,5,18), tc(0,0,5,22), 'orig', 'edit')

    # ── 段2（从 edit3 开始，首个变换是 edit→orig）──
    he(2, tc(0,0,5,22),  tc(0,0,5,28))
    to_(2, tc(0,0,5,28), tc(0,0,6,3))     # da1: edit3→ori3
    ho(2, tc(0,0,6,3),   tc(0,0,6,8))
    te(2, tc(0,0,6,8),   tc(0,0,6,12))
    he(2, tc(0,0,6,12),  tc(0,0,6,17))
    to_(2, tc(0,0,6,17), tc(0,0,6,21))
    ho(2, tc(0,0,6,21),  tc(0,0,6,26))
    te(2, tc(0,0,6,26),  tc(0,0,7,0))     # da4: STAY on edit3
    he(2, tc(0,0,7,0),   tc(0,0,7,13))
    it(2, 3, tc(0,0,7,13), tc(0,0,7,18), 'edit', 'orig')

    # ── 段3（从 ori4 开始，推算延续节奏）──────
    # da1 由用户确认: 7:22→7:26；后续以 PERIOD=10帧 为哒与哒之间的周期
    WARP   = 4  / 30   # 4帧变形
    PERIOD = 10 / 30   # 10帧 = 变形4帧 + hold6帧

    seg3_start = tc(0,0,7,18)             # 7.600s，落在 ori4
    d1 = tc(0,0,7,22)                     # 7.733s，用户给出
    das4 = [d1 + i * PERIOD for i in range(5)]

    warp_t  = ['to_edit', 'to_orig', 'to_edit', 'to_orig', 'to_edit']
    hold_t  = ['hold_orig', 'hold_edit', 'hold_orig', 'hold_edit', 'hold_orig']

    cur = seg3_start
    for i, da in enumerate(das4):
        if da > cur + 1e-4:
            ev.append({'type': hold_t[i], 'sec': 3, 'glitch': 'none',
                       'start': cur, 'end': da})
        ev.append({'type': warp_t[i], 'sec': 3, 'start': da, 'end': da + WARP})
        cur = da + WARP

    if audio_duration > cur + 1e-4:
        he(3, cur, audio_duration, 'end')

    return ev


# ════════════════ 帧渲染 ════════════════

def find_event(events: list, t: float):
    for ev in events:
        if ev['start'] - 1e-4 <= t < ev['end'] + 1e-4:
            return ev
    return events[-1]


def render_frame(t: float, events: list, sections: list,
                 glitch_intensity: float) -> np.ndarray:
    """
    sections[i] = {
      'orig': uint8 RGB,  'edit': uint8 RGB,
      'orig_f': float32,  'edit_f': float32,
      'flow_oe': ndarray,           # orig→edit
      'inter_flow': ndarray|None,   # edit_i → orig_{i+1}
    }
    """
    ev = find_event(events, t)
    dur  = max(1e-6, ev['end'] - ev['start'])
    prog = min(1.0, max(0.0, (t - ev['start']) / dur))
    fseed = int(t * 1000) & 0xFFFFFF
    etype = ev['type']

    sec = ev.get('sec', ev.get('from_sec', 0))
    sd  = sections[sec]

    if etype == 'hold_orig':
        frame = sd['orig'].copy()
        gs = 0.0
        glitch = ev.get('glitch', 'none')
        if glitch == 'start': gs = max(0.0, 1 - prog / 0.4) * glitch_intensity
        if glitch == 'end':   gs = max(0.0, (prog - 0.6) / 0.4) * glitch_intensity
        if gs > 0.05:
            frame = apply_glitch(frame, gs, fseed)
        return frame

    elif etype == 'hold_edit':
        frame = sd['edit'].copy()
        gs = 0.0
        glitch = ev.get('glitch', 'none')
        if glitch == 'end': gs = max(0.0, (prog - 0.6) / 0.4) * glitch_intensity
        if gs > 0.05:
            frame = apply_glitch(frame, gs, fseed)
        return frame

    elif etype == 'to_edit':
        eased = ease_inout(prog)
        mb = 5 if 0.12 < prog < 0.88 else 1
        return np.clip(
            warp_frame(sd['orig_f'], sd['edit_f'], sd['flow_oe'], eased, mb),
            0, 255).astype(np.uint8)

    elif etype == 'to_orig':
        eased = ease_inout(prog)
        mb = 5 if 0.12 < prog < 0.88 else 1
        # 反向流 = 负的 flow_oe
        flow_eo = -sd['flow_oe']
        return np.clip(
            warp_frame(sd['edit_f'], sd['orig_f'], flow_eo, eased, mb),
            0, 255).astype(np.uint8)

    elif etype == 'inter_trans':
        from_sec   = ev['from_sec']
        to_sec     = ev['to_sec']
        from_state = ev.get('from_state', 'edit')
        to_state   = ev.get('to_state',   'orig')
        sd_from    = sections[from_sec]
        sd_to      = sections[to_sec]
        eased = ease_inout(prog)
        mb = 3 if 0.15 < prog < 0.85 else 1
        src_f = sd_from['edit_f'] if from_state == 'edit' else sd_from['orig_f']
        dst_f = sd_to['edit_f']   if to_state   == 'edit' else sd_to['orig_f']
        if from_state == 'orig' and to_state == 'edit':
            flow = (sd_from.get('inter_flow_oe')
                    if sd_from.get('inter_flow_oe') is not None
                    else sd_from['flow_oe'])
        else:
            flow = (sd_from['inter_flow']
                    if sd_from['inter_flow'] is not None
                    else sd_from['flow_oe'])
        return np.clip(
            warp_frame(src_f, dst_f, flow, eased, mb),
            0, 255).astype(np.uint8)

    return sections[sec]['orig'].copy()


# ════════════════ 主函数 ════════════════

def create_multi_flashback_video(
    image_pairs:    list,          # [(orig_path, edit_path), ...]
    audio_path:     str,
    output_path:    str   = "output/video.mp4",
    width:          int   = 1080,
    height:         int   = 1080,
    fps:            int   = 30,
    glitch:         float = 8.0,
    trans_dur:      float = 0.12,
    inter_trans:    float = 0.35,
    onset_delta:    float = 0.08,
    preview_beats:  bool  = False,
    manual_timing:  bool  = False,  # 使用 time.md 硬编码时间码
):
    n = len(image_pairs)

    # ── 节拍检测
    onsets_per_seg, audio_duration = detect_onsets(
        audio_path, n_segments=n, delta=onset_delta)

    if preview_beats:
        print("\n──── 节拍预览（--preview-beats 模式）────")
        n_seg = len(onsets_per_seg)
        bass_times = [(ons[0] if ons else i * audio_duration / n_seg)
                      for i, ons in enumerate(onsets_per_seg)]
        for i, ons in enumerate(onsets_per_seg):
            bass = ons[0] if ons else '?'
            next_b = bass_times[i + 1] if i + 1 < n_seg else None
            das = _ensure_5_das(ons, bass if isinstance(bass, float) else 0, next_b, audio_duration)
            print(f"段{i+1}: bass={bass if isinstance(bass,float) else '?':.3f}s  "
                  f"5哒={[round(t,3) for t in das]}")
        return

    # ── 加载图片
    print("\n加载图片并计算光流 ...")
    sections = []
    for i, (orig_p, edit_p) in enumerate(image_pairs):
        print(f"  段{i+1}: {Path(orig_p).name} ↔ {Path(edit_p).name}")
        orig = load_cover(orig_p, width, height)
        edit = load_cover(edit_p, width, height)
        flow_oe = compute_flow(orig, edit)
        sections.append({
            'orig':   orig,
            'edit':   edit,
            'orig_f': orig.astype(np.float32),
            'edit_f': edit.astype(np.float32),
            'flow_oe': flow_oe,
            'inter_flow':    None,   # edit_i → orig_{i+1}
            'inter_flow_oe': None,   # orig_i → edit_{i+1}
        })

    # ── 段间过渡光流（双向）
    for i in range(n - 1):
        print(f"  段间光流 {i+1}→{i+2} ...")
        sections[i]['inter_flow']    = compute_flow(sections[i]['edit'],  sections[i+1]['orig'])
        sections[i]['inter_flow_oe'] = compute_flow(sections[i]['orig'], sections[i+1]['edit'])

    # ── 构建时间轴
    if manual_timing:
        events = build_manual_timeline(audio_duration)
        print("  使用手动时间码（time.md）")
    else:
        events = build_full_timeline(onsets_per_seg, audio_duration, trans_dur, inter_trans)

    total_frames = int(audio_duration * fps) + 1
    print(f"\n总时长: {audio_duration:.2f}s  |  帧数: {total_frames}  |  {fps}fps")

    # ── ffmpeg pipe（避免写海量 PNG 文件）
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{width}x{height}', '-pix_fmt', 'rgb24',
        '-r', str(fps), '-i', 'pipe:0',
        '-i', audio_path,
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'fast',
        '-c:a', 'aac', '-b:a', '192k',
        '-shortest',
        output_path,
    ]
    print(f"启动 ffmpeg → {output_path}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                             stderr=subprocess.DEVNULL)

    print("渲染帧（pipe to ffmpeg）...")
    try:
        for i in range(total_frames):
            t = i / fps
            frame = render_frame(t, events, sections, glitch)
            proc.stdin.write(frame.tobytes())
            if i % 30 == 0 or i == total_frames - 1:
                ev = find_event(events, t)
                print(f"  [{i/total_frames*100:5.1f}%] frame {i}/{total_frames} "
                      f"t={t:.2f}s [{ev['type']}]")
        proc.stdin.close()
        proc.wait()
    except BrokenPipeError:
        proc.wait()
        raise RuntimeError("ffmpeg 管道中断，请检查输出路径和格式")

    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 退出码: {proc.returncode}")

    print(f"\n✓ 完成: {os.path.abspath(output_path)}")


# ════════════════ CLI ════════════════

def main():
    import argparse
    p = argparse.ArgumentParser(
        description='Multi-segment Beat-Synced Flashback Video',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例（4段，每段不同图片）:
  python flashback_multi.py \\
    --pairs orig1.jpg edit1.jpg orig2.jpg edit2.jpg orig3.jpg edit3.jpg orig4.jpg edit4.jpg \\
    --audio music.mp3 --output output/video.mp4

测试（4段用同一组图）:
  python flashback_multi.py \\
    --pairs orig.jpg edit.jpg orig.jpg edit.jpg orig.jpg edit.jpg orig.jpg edit.jpg \\
    --audio music.mp3

查看检测到的节拍时间点:
  python flashback_multi.py --pairs ... --audio music.mp3 --preview-beats
        """)
    p.add_argument('--pairs', nargs='+', required=True,
                   help='图片对列表: orig1 edit1 orig2 edit2 ...')
    p.add_argument('--audio',   required=True, help='音频文件路径')
    p.add_argument('--output',  default='output/music_flashback.mp4')
    p.add_argument('--width',   type=int,   default=1080)
    p.add_argument('--height',  type=int,   default=1080)
    p.add_argument('--fps',     type=int,   default=30)
    p.add_argument('--glitch',  type=float, default=8.0)
    p.add_argument('--trans-dur', type=float, default=0.12,
                   help='每个哒的变形时长（秒，默认 0.12）')
    p.add_argument('--inter-trans', type=float, default=0.35,
                   help='段间过渡时长（秒）')
    p.add_argument('--onset-delta', type=float, default=0.08,
                   help='onset 检测灵敏度（越小越灵敏，默认 0.08）')
    p.add_argument('--preview-beats', action='store_true',
                   help='只打印检测到的节拍时间点，不渲染视频')
    p.add_argument('--manual-timing', action='store_true',
                   help='使用 time.md 硬编码时间码（前3段精确，第4段推算）')
    args = p.parse_args()

    pairs_flat = args.pairs
    if len(pairs_flat) % 2 != 0:
        print("ERROR: --pairs 必须是偶数个（orig edit 成对）"); sys.exit(1)
    pairs = [(pairs_flat[i], pairs_flat[i+1]) for i in range(0, len(pairs_flat), 2)]

    create_multi_flashback_video(
        image_pairs   = pairs,
        audio_path    = args.audio,
        output_path   = args.output,
        width         = args.width,
        height        = args.height,
        fps           = args.fps,
        glitch        = args.glitch,
        trans_dur     = args.trans_dur,
        inter_trans   = args.inter_trans,
        onset_delta   = args.onset_delta,
        preview_beats = args.preview_beats,
        manual_timing = args.manual_timing,
    )


if __name__ == '__main__':
    main()
