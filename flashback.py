#!/usr/bin/env python3
"""
Flashback Video Generator v4 — 纯 Python/OpenCV 渲染（无需 Playwright）
  - OpenCV Farneback 光流 + cv2.remap 双向 warp
  - numpy 5步 Gaussian 运动模糊
  - numpy 故障特效（水平位移 + 色差）
  - 直接写帧文件 → ffmpeg 合成

Usage:
  python flashback.py input/original.png input/edited.png [output/out.mp4] [options]
"""

import os, sys, shutil, subprocess, tempfile, math
from pathlib import Path
from typing import Optional

try:
    import cv2
    import numpy as np
except ImportError:
    print("ERROR: pip install opencv-python-headless")
    sys.exit(1)


# ─────────────── 图像预处理 ───────────────

def load_cover(path: str, w: int, h: int) -> np.ndarray:
    """加载图片并 cover-fit 到目标尺寸，返回 uint8 RGB numpy 数组"""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"无法读取: {path}")
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = int(iw * scale + 0.5), int(ih * scale + 0.5)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    img = img[y0:y0+h, x0:x0+w]
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ─────────────── 光流计算 ───────────────

def compute_flow(orig_rgb: np.ndarray, edit_rgb: np.ndarray) -> np.ndarray:
    """Farneback 稠密光流，返回 float32 (H,W,2)"""
    og = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    eg = cv2.cvtColor(edit_rgb, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        og, eg, None,
        pyr_scale=0.5, levels=4, winsize=21,
        iterations=4, poly_n=7, poly_sigma=1.5,
        flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN,
    )
    flow[:,:,0] = cv2.GaussianBlur(flow[:,:,0], (9,9), 0)
    flow[:,:,1] = cv2.GaussianBlur(flow[:,:,1], (9,9), 0)
    return flow  # (H,W,2): [dx, dy]


# ─────────────── 光流 warp ───────────────

def make_remap(flow: np.ndarray, t: float, W: int, H: int):
    """
    双向 warp 的采样坐标。
    源图：当前位置 + flow*t    （沿流方向移动了 t 比例）
    目图：当前位置 - flow*(1-t)（沿反方向移动了 1-t 比例）
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = flow[:,:,0], flow[:,:,1]
    src_x = np.clip(xx + dx * t,       0, W-1).astype(np.float32)
    src_y = np.clip(yy + dy * t,       0, H-1).astype(np.float32)
    dst_x = np.clip(xx - dx * (1 - t), 0, W-1).astype(np.float32)
    dst_y = np.clip(yy - dy * (1 - t), 0, H-1).astype(np.float32)
    return src_x, src_y, dst_x, dst_y


def warp_frame(src: np.ndarray, dst: np.ndarray,
               flow: np.ndarray, progress: float,
               motion_blur_steps: int = 5) -> np.ndarray:
    """
    双向光流变形 + Gaussian 运动模糊。
    src/dst: float32 RGB (H,W,3)
    """
    H, W = src.shape[:2]

    if motion_blur_steps <= 1:
        sx, sy, dx2, dy2 = make_remap(flow, progress, W, H)
        warped_src = cv2.remap(src, sx, sy, cv2.INTER_LINEAR)
        warped_dst = cv2.remap(dst, dx2, dy2, cv2.INTER_LINEAR)
        return warped_src * (1 - progress) + warped_dst * progress

    # 5步 Gaussian 权重
    half = 0.22
    ts = [np.clip(progress + (i / (motion_blur_steps-1) - 0.5) * 2 * half, 0.0, 1.0)
          for i in range(motion_blur_steps)]
    gw = np.array([math.exp(-4 * (i/(motion_blur_steps-1) - 0.5)**2)
                   for i in range(motion_blur_steps)], dtype=np.float32)
    gw /= gw.sum()

    out = np.zeros_like(src, dtype=np.float32)
    for t_step, w in zip(ts, gw):
        sx, sy, dx2, dy2 = make_remap(flow, t_step, W, H)
        ws = cv2.remap(src, sx, sy, cv2.INTER_LINEAR)
        wd = cv2.remap(dst, dx2, dy2, cv2.INTER_LINEAR)
        out += (ws * (1 - t_step) + wd * t_step) * w

    return out


# ─────────────── 故障特效 ───────────────

def seeded_rand(seed: int, idx: int) -> float:
    s = ((seed * 9301 + idx * 49297) ^ (seed << 3)) & 0x7FFFFFFF
    s = (s ^ (s >> 13)) * 1540483477 & 0x7FFFFFFF
    return ((s ^ (s >> 15)) & 0x7FFFFFFF) / 0x7FFFFFFF


def apply_glitch(img: np.ndarray, strength: float, seed: int) -> np.ndarray:
    """水平扫描线位移 + 色差故障，img 为 uint8 RGB"""
    if strength < 0.05:
        return img
    out = img.copy()
    H, W = img.shape[:2]
    bands = int(strength * 1.8) + 1

    for b in range(bands):
        y0  = int(seeded_rand(seed, b*4    ) * H)
        bh  = int(seeded_rand(seed, b*4 + 1) * 14) + 2
        dx  = round((seeded_rand(seed, b*4 + 2) - 0.5) * strength * 3.2)
        y1  = min(y0 + bh, H)
        if dx == 0:
            continue
        row_slice = slice(y0, y1)
        if dx > 0:
            out[row_slice, dx:] = img[row_slice, :-dx]
            out[row_slice, :dx] = img[row_slice, :dx]
        else:
            dx = -dx
            out[row_slice, :-dx] = img[row_slice, dx:]
            out[row_slice, -dx:] = img[row_slice, -dx:]

    # 色差（R 右移，B 左移）
    if strength > 1.5:
        aberr = max(1, int(strength * 0.38))
        result = out.copy()
        result[:, aberr:,  0] = out[:, :-aberr, 0]   # R 右移
        result[:, :-aberr, 2] = out[:, aberr:,  2]   # B 左移
        out = result

    # 随机细线
    if strength > 3:
        n_lines = int(strength * 0.6)
        for i in range(n_lines):
            y   = int(seeded_rand(seed, 100 + i) * H)
            alp = seeded_rand(seed, 200 + i) * 0.3
            col = 255 if seeded_rand(seed, 300 + i) > 0.5 else 0
            out[y] = np.clip(out[y].astype(int) + int((col - out[y].mean()) * alp), 0, 255).astype(np.uint8)

    return out


# ─────────────── ease-in-out ───────────────

def ease_inout(x: float) -> float:
    if x < 0.5:
        return 2 * x * x
    return 1 - (-2 * x + 2) ** 2 / 2


# ─────────────── 时间轴 ───────────────

def build_timeline(hold_time, flash_time, flash_count, trans_dur):
    tl = []
    t = 0.0
    tl.append({'s': t, 'e': t + hold_time, 'type': 'orig', 'glitch': 'start'}); t += hold_time
    for i in range(flash_count):
        last = (i == flash_count - 1)
        tl.append({'s': t, 'e': t + trans_dur,  'type': 'to_edit'});              t += trans_dur
        tl.append({'s': t, 'e': t + flash_time, 'type': 'edit'});                  t += flash_time
        tl.append({'s': t, 'e': t + trans_dur,  'type': 'to_orig'});              t += trans_dur
        hold = hold_time if last else flash_time
        tl.append({'s': t, 'e': t + hold, 'type': 'orig', 'glitch': 'end' if last else 'none'}); t += hold
    return tl, t


def find_seg(tl, t):
    for s in tl:
        if s['s'] - 1e-4 <= t < s['e'] + 1e-4:
            return s
    return tl[-1]


# ─────────────── 主函数 ───────────────

def create_flashback_video(
    original_image_path: str,
    edited_image_path:   str,
    output_path:         str   = "output/flashback.mp4",
    width:               int   = 1080,
    height:              int   = 1080,
    fps:                 int   = 30,
    hold_time:           float = 0.3,
    flash_time:          float = 0.25,
    flash_count:         int   = 3,
    transition_duration: float = 0.12,
    glitch_intensity:    float = 8.0,
):
    for p in [original_image_path, edited_image_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"图片不存在: {p}")

    print("加载并预处理图片 ...")
    orig = load_cover(original_image_path, width, height)   # uint8 RGB
    edit = load_cover(edited_image_path,   width, height)

    print("计算光流 (Farneback) ...")
    flow = compute_flow(orig, edit)
    print(f"  完成，dx max={flow[:,:,0].max():.1f}px dy max={flow[:,:,1].max():.1f}px")

    # 浮点版本（用于 warp 混合）
    orig_f = orig.astype(np.float32)
    edit_f = edit.astype(np.float32)

    timeline, total_dur = build_timeline(hold_time, flash_time, flash_count, transition_duration)
    total_frames = int(total_dur * fps) + 1
    print(f"总时长: {total_dur:.3f}s  |  帧数: {total_frames}  |  {fps}fps")

    frames_dir = tempfile.mkdtemp(prefix='flashback_frames_')
    print(f"临时帧目录: {frames_dir}")

    try:
        print("渲染帧 ...")
        for i in range(total_frames):
            t   = i / fps
            seg = find_seg(timeline, t)
            dur = max(1e-6, seg['e'] - seg['s'])
            prog = min(1.0, max(0.0, (t - seg['s']) / dur))
            fseed = int(t * 1000) & 0xFFFFFF

            frame: Optional[np.ndarray] = None

            stype = seg['type']

            if stype == 'orig':
                frame = orig.copy()
                gs = 0.0
                if seg['glitch'] == 'start':
                    gs = max(0.0, 1 - prog / 0.4) * glitch_intensity
                elif seg['glitch'] == 'end':
                    gs = max(0.0, (prog - 0.6) / 0.4) * glitch_intensity
                if gs > 0.05:
                    frame = apply_glitch(frame, gs, fseed)

            elif stype == 'edit':
                frame = edit.copy()

            elif stype in ('to_edit', 'to_orig'):
                src_f, dst_f = (orig_f, edit_f) if stype == 'to_edit' else (edit_f, orig_f)
                eased = ease_inout(prog)
                # 中段开启运动模糊，首尾帧（prog<0.12 or >0.88）关闭避免残影
                mb_steps = 5 if 0.12 < prog < 0.88 else 1
                warped = warp_frame(src_f, dst_f, flow, eased, mb_steps)
                frame = np.clip(warped, 0, 255).astype(np.uint8)

            # RGB → BGR for cv2.imwrite
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(frames_dir, f"frame_{i:06d}.png"), frame_bgr)

            if i % 10 == 0 or i == total_frames - 1:
                print(f"  [{i/total_frames*100:5.1f}%] frame {i}/{total_frames}  t={t:.3f}s  [{stype}]")

        # ffmpeg 合成
        if not shutil.which('ffmpeg'):
            raise RuntimeError("未找到 ffmpeg")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        pattern = os.path.join(frames_dir, "frame_%06d.png")
        cmd = ['ffmpeg', '-y', '-framerate', str(fps), '-i', pattern,
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'fast',
               output_path]
        print(f"\nffmpeg 合成 → {output_path}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stderr[-2000:])
            raise RuntimeError("ffmpeg 失败")
        print(f"\n✓ 完成: {os.path.abspath(output_path)}")

    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)


# ─────────────── CLI ───────────────

def main():
    import argparse
    p = argparse.ArgumentParser(description='Flashback Video Generator v4 — 纯 Python/OpenCV')
    p.add_argument('original'); p.add_argument('edited')
    p.add_argument('output', nargs='?', default='output/flashback.mp4')
    p.add_argument('--width',       type=int,   default=1080)
    p.add_argument('--height',      type=int,   default=1080)
    p.add_argument('--fps',         type=int,   default=30)
    p.add_argument('--hold-time',   type=float, default=0.3)
    p.add_argument('--flash-time',  type=float, default=0.25)
    p.add_argument('--flash-count', type=int,   default=3)
    p.add_argument('--transition',  type=float, default=0.12)
    p.add_argument('--glitch',      type=float, default=8.0)
    args = p.parse_args()
    create_flashback_video(
        args.original, args.edited, args.output,
        args.width, args.height, args.fps,
        args.hold_time, args.flash_time, args.flash_count,
        args.transition, args.glitch,
    )

if __name__ == '__main__':
    main()
