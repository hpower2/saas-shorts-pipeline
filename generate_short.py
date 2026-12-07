#!/usr/bin/env python3
"""
Viral 9:16 SaaS Shorts Video Pipeline (1080x1920, 30fps, H.264 yuv420p, -14 LUFS AAC).

Usage:
  python3 -u generate_short.py --script scripts/short_1.json --output ~/Downloads/short_1.mp4 [--qa-dir qa/]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH = 1080
HEIGHT = 1920
FPS = 30
BG_LOOP_SECONDS = 6
BG_LOOP_FRAMES = BG_LOOP_SECONDS * FPS  # 180 frames seamless loop

THEMES: dict[str, dict[str, Any]] = {
    "cyber_red": {
        "sky_top": (8, 6, 22),
        "sky_mid": (26, 10, 42),
        "horizon": (255, 45, 115),
        "grid_color": (0, 238, 255),
        "particle_a": (255, 70, 130),
        "particle_b": (0, 240, 255),
        "accent_primary": (255, 230, 0),    # Bright Hormozi yellow
        "accent_secondary": (57, 255, 20),  # Neon green
        "badge_bg": (255, 45, 115),
        "url_glow": (0, 238, 255),
    },
    "cyber_emerald": {
        "sky_top": (6, 14, 24),
        "sky_mid": (14, 24, 48),
        "horizon": (16, 220, 145),
        "grid_color": (138, 92, 255),
        "particle_a": (57, 255, 130),
        "particle_b": (150, 110, 255),
        "accent_primary": (255, 230, 0),
        "accent_secondary": (57, 255, 20),
        "badge_bg": (16, 185, 129),
        "url_glow": (57, 255, 130),
    },
}


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(cmd: list[str], desc: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    log(f"RUN ({desc}): {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        log(f"ERROR ({desc}) rc={proc.returncode}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        raise RuntimeError(f"Command failed ({desc}): rc={proc.returncode}")
    return proc


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip())


def find_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


BOLD_DISPLAY_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]

UI_BOLD_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
]

UI_REG_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]

MONO_BOLD_FONTS = [
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]


@dataclass
class CaptionChunk:
    words: list[str]
    start: float
    end: float
    word_times: list[tuple[float, float]]
    highlight_color_idx: int


def split_into_chunks(text: str, min_words: int = 2, max_words: int = 4) -> list[list[str]]:
    raw_words = [w for w in text.strip().split() if w]
    if not raw_words:
        return []
    chunks: list[list[str]] = []
    cur: list[str] = []
    for w in raw_words:
        cur.append(w)
        # Prefer breaking on punctuation or when char count gets wide
        total_chars = sum(len(x) for x in cur) + max(0, len(cur) - 1)
        ends_punct = bool(re.search(r"[.!?,;:—]$", w))
        if len(cur) >= max_words or (len(cur) >= min_words and (ends_punct or total_chars >= 18)):
            chunks.append(cur)
            cur = []
    if cur:
        if len(cur) == 1 and chunks and len(chunks[-1]) < max_words:
            chunks[-1].extend(cur)
        else:
            chunks.append(cur)
    return chunks


def build_voiceover_and_timings(
    spec: dict[str, Any], workdir: Path
) -> tuple[Path, list[CaptionChunk], float, float]:
    """
    Generate per-beat voiceover with macOS `say`, trim silence for tight zero-dead-air
    pacing, mix subtle copyright-free synth bed, normalize to -14 LUFS stereo AAC-ready WAV.

    Returns: (final_audio_wav, caption_chunks, cta_start_time, total_duration)
    """
    voice = spec.get("voice", "Daniel")
    rate = int(spec.get("rate", 200))
    hook = spec["hook"].strip()
    beats: list[str] = [b.strip() for b in spec["beats"] if b.strip()]
    cta_vo = spec.get("cta_voiceover") or (
        f"{spec['cta_headline']}. Visit {spec['cta_url']}. {spec.get('price_badge', '')}. Link in bio."
    )

    story_segments = [hook] + beats
    all_segments = story_segments + [cta_vo.strip()]

    log(f"Synthesizing {len(all_segments)} voiceover segments (voice={voice}, rate={rate} WPM)...")

    seg_wavs: list[Path] = []
    seg_durations: list[float] = []

    for idx, text in enumerate(all_segments):
        aiff_path = workdir / f"seg_{idx:02d}.aiff"
        wav_path = workdir / f"seg_{idx:02d}.wav"
        # Clean markdown/special symbols for natural TTS
        spoken = text.replace("—", ", ").replace("•", ", ")
        run_cmd(["say", "-v", voice, "-r", str(rate), "-o", str(aiff_path), spoken], f"TTS seg {idx}")
        # Trim leading/trailing silence tightly so there is zero dead air
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(aiff_path),
                "-af",
                (
                    "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-42dB:"
                    "detection=peak,"
                    "areverse,"
                    "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-42dB:"
                    "detection=peak,"
                    "areverse,"
                    "aresample=48000"
                ),
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            f"Trim silence seg {idx}",
        )
        dur = probe_duration(wav_path)
        log(f"  Segment {idx:02d}: {dur:.2f}s | {text[:64]}")
        seg_wavs.append(wav_path)
        seg_durations.append(dur)

    # Build concatenated voice track with tight punchy gaps
    gap_beat = 0.08
    gap_before_cta = 0.18
    cta_min_duration = 6.0

    # Create silence files
    sil_beat = workdir / "sil_beat.wav"
    sil_cta = workdir / "sil_cta.wav"
    run_cmd(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={gap_beat}", str(sil_beat)],
        "Make beat gap",
    )
    run_cmd(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={gap_before_cta}", str(sil_cta)],
        "Make CTA gap",
    )

    concat_list_path = workdir / "concat.txt"
    concat_entries: list[Path] = []
    caption_chunks: list[CaptionChunk] = []

    t = 0.0
    color_counter = 0
    for idx, text in enumerate(story_segments):
        dur = seg_durations[idx]
        seg_start = t
        seg_end = t + dur
        concat_entries.append(seg_wavs[idx])

        # Split into 2-4 word Hormozi chunks and distribute time by character weight
        word_groups = split_into_chunks(text, min_words=2, max_words=4)
        weights = [sum(max(2, len(re.sub(r"[^A-Za-z0-9]", "", w))) for w in grp) for grp in word_groups]
        total_w = max(1, sum(weights))
        cur_t = seg_start
        for grp, w_sum in zip(word_groups, weights):
            c_dur = dur * (w_sum / total_w)
            c_start = cur_t
            c_end = min(seg_end, cur_t + c_dur)
            # Word-level timing inside chunk
            w_weights = [max(2, len(re.sub(r"[^A-Za-z0-9]", "", w))) for w in grp]
            w_total = max(1, sum(w_weights))
            wt_list: list[tuple[float, float]] = []
            wt_cur = c_start
            for ww in w_weights:
                wd = (c_end - c_start) * (ww / w_total)
                wt_list.append((wt_cur, wt_cur + wd))
                wt_cur += wd
            caption_chunks.append(
                CaptionChunk(
                    words=grp,
                    start=c_start,
                    end=c_end,
                    word_times=wt_list,
                    highlight_color_idx=color_counter % 2,
                )
            )
            color_counter += 1
            cur_t = c_end

        t = seg_end
        if idx < len(story_segments) - 1:
            concat_entries.append(sil_beat)
            t += gap_beat
        else:
            concat_entries.append(sil_cta)
            t += gap_before_cta

    cta_start_time = t
    cta_vo_dur = seg_durations[-1]
    concat_entries.append(seg_wavs[-1])
    t += cta_vo_dur

    # Ensure CTA end-card is at least 6.0 seconds
    cta_pad = max(0.4, cta_min_duration - cta_vo_dur)
    sil_tail = workdir / "sil_tail.wav"
    run_cmd(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={cta_pad:.3f}", str(sil_tail)],
        "Make CTA tail pad",
    )
    concat_entries.append(sil_tail)
    t += cta_pad

    with open(concat_list_path, "w", encoding="utf-8") as f:
        for p in concat_entries:
            f.write(f"file '{p}'\n")

    voice_raw_wav = workdir / "voice_raw.wav"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-c:a",
            "pcm_s16le",
            str(voice_raw_wav),
        ],
        "Concat voiceover",
    )

    total_duration = probe_duration(voice_raw_wav)
    log(
        f"Voiceover assembled: total={total_duration:.2f}s, "
        f"cta_start={cta_start_time:.2f}s (cta_len={total_duration - cta_start_time:.2f}s), "
        f"caption_chunks={len(caption_chunks)}"
    )

    # Generate subtle copyright-free procedural dark synthwave bed + mix + -14 LUFS loudnorm
    # Warm pulsing bass + fifth harmonic pad at very low volume (-24 dB under voice)
    bed_wav = workdir / "synth_bed.wav"
    expr = (
        "0.055*(sin(2*PI*55*t)*(0.55+0.45*sin(2*PI*2*t))"
        "+0.5*sin(2*PI*82.41*t)*(0.5+0.5*sin(2*PI*1*t))"
        "+0.35*sin(2*PI*110*t)*(0.6+0.4*sin(2*PI*4*t))"
        "+0.2*sin(2*PI*164.81*t)*sin(2*PI*0.25*t))"
    )
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc={expr}|{expr}:s=48000:d={total_duration:.3f}",
            "-af",
            f"lowpass=f=650,afade=t=in:st=0:d=0.6,afade=t=out:st={max(0.0, total_duration-0.8):.3f}:d=0.8",
            "-c:a",
            "pcm_s16le",
            str(bed_wav),
        ],
        "Generate procedural synth bed",
    )

    # Mix voice (boosted clarity) + subtle synth bed, then 2-pass loudnorm to -14 LUFS
    mixed_wav = workdir / "mixed_pre_norm.wav"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(voice_raw_wav),
            "-i",
            str(bed_wav),
            "-filter_complex",
            (
                "[0:a]highpass=f=85,acompressor=threshold=-18dB:ratio=3:attack=5:release=60,volume=1.0[v];"
                "[1:a]volume=0.30[b];"
                "[v][b]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[m]"
            ),
            "-map",
            "[m]",
            "-c:a",
            "pcm_s16le",
            str(mixed_wav),
        ],
        "Mix voice + synth bed",
    )

    final_wav = workdir / "audio_lufs14.wav"
    # Pass 1 loudnorm measurement
    meas = run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mixed_wav),
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=7:print_format=json",
            "-f",
            "null",
            "-",
        ],
        "Loudnorm pass 1 measure",
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", meas.stderr, re.DOTALL)
    if m:
        stats = json.loads(m.group(0))
        ln_filter = (
            f"loudnorm=I=-14:TP=-1.5:LRA=7:linear=true:"
            f"measured_I={stats['input_i']}:"
            f"measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:"
            f"measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}"
        )
        log(f"Loudnorm pass 1 measured_I={stats['input_i']} LUFS -> normalizing to -14.0 LUFS")
    else:
        ln_filter = "loudnorm=I=-14:TP=-1.5:LRA=7"
        log("Loudnorm pass 1 JSON not parsed, falling back to single-pass loudnorm")

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mixed_wav),
            "-af",
            ln_filter,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(final_wav),
        ],
        "Loudnorm pass 2 (-14 LUFS)",
    )

    return final_wav, caption_chunks, cta_start_time, total_duration


def generate_background_loop(theme_name: str) -> list[np.ndarray]:
    """
    Pre-render a seamless 6-second (180-frame) 1080x1920 hypnotic synthwave cyber-grid
    + aurora horizon + drifting neon particles background loop using vectorized numpy.
    """
    theme = THEMES.get(theme_name, THEMES["cyber_red"])
    t0 = time.time()
    log(f"Pre-rendering {BG_LOOP_FRAMES} seamless cyber-grid background frames (theme={theme_name})...")

    # Compute at 540x960 and upscale 2x with PIL bilinear for ultra-smooth glow + 4x speed!
    w, h = WIDTH // 2, HEIGHT // 2  # 540 x 960
    horizon_y = int(h * 0.54)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x_norm = (xx - w / 2.0) / (w / 2.0)  # -1..1

    # Static sky gradient + horizon glow
    sky_top = np.array(theme["sky_top"], dtype=np.float32)
    sky_mid = np.array(theme["sky_mid"], dtype=np.float32)
    horizon_col = np.array(theme["horizon"], dtype=np.float32)
    grid_col = np.array(theme["grid_color"], dtype=np.float32)
    part_a = np.array(theme["particle_a"], dtype=np.float32)
    part_b = np.array(theme["particle_b"], dtype=np.float32)

    base = np.zeros((h, w, 3), dtype=np.float32)
    sky_t = np.clip(yy / max(1, horizon_y), 0.0, 1.0)[..., None]
    base += sky_top * (1.0 - sky_t) + sky_mid * sky_t

    # Horizon neon glow band
    dist_h = np.abs(yy - horizon_y) / (h * 0.14)
    glow_band = np.exp(-dist_h * dist_h * 1.8)[..., None]
    base += horizon_col * glow_band * 0.55

    # Retro glowing sun disc above horizon
    sun_cx, sun_cy = w / 2.0, horizon_y - h * 0.06
    sun_r = np.sqrt((xx - sun_cx) ** 2 + (yy - sun_cy) ** 2)
    sun_mask = np.clip(1.0 - (sun_r - 95.0) / 14.0, 0.0, 1.0)
    # Only above horizon
    sun_mask *= (yy < horizon_y).astype(np.float32)
    # Horizontal synthwave scan-cuts on lower half of sun
    scan_cut = np.where(
        (yy > sun_cy + 10) & (((yy - sun_cy) % 12) < 4),
        0.15,
        1.0,
    ).astype(np.float32)
    sun_glow = np.exp(-((sun_r / 155.0) ** 2)) * 0.35
    sun_grad = np.clip((yy - (sun_cy - 95.0)) / 190.0, 0.0, 1.0)
    sun_col = np.array([255.0, 210.0, 60.0], dtype=np.float32) * (1.0 - sun_grad[..., None]) + horizon_col * sun_grad[..., None]
    base += sun_col * (sun_mask * scan_cut)[..., None] * 0.72 + horizon_col * sun_glow[..., None]

    # Floor perspective depth map for y >= horizon_y
    floor_mask = (yy >= horizon_y).astype(np.float32)
    dy = np.maximum(yy - horizon_y, 2.0) / (h - horizon_y)  # 0..1
    z_depth = 1.0 / (dy + 0.06)  # perspective depth
    x_world = x_norm * z_depth * 0.95

    # Distance fade on floor
    floor_fade = np.clip(dy * 1.45, 0.0, 1.0) * floor_mask

    # Vignette to keep center captions high-contrast
    vx = (xx - w / 2.0) / (w * 0.55)
    vy = (yy - h / 2.0) / (h * 0.55)
    vignette = np.clip(1.0 - 0.42 * (vx * vx + vy * vy), 0.38, 1.0)[..., None]

    # Deterministic floating neon particles (seamless wrap in 180 frames!)
    rng = np.random.default_rng(42 if theme_name == "cyber_red" else 99)
    n_particles = 46
    p_x0 = rng.uniform(0.05 * w, 0.95 * w, n_particles)
    p_y0 = rng.uniform(0.0, h, n_particles)
    p_speed = rng.choice([1.0, 2.0], size=n_particles) * (h / BG_LOOP_FRAMES)
    p_amp = rng.uniform(8.0, 24.0, n_particles)
    p_phase = rng.uniform(0, 2 * math.pi, n_particles)
    p_rad = rng.uniform(2.0, 5.5, n_particles)
    p_is_a = rng.random(n_particles) > 0.5

    # Vertical grid lines (static in x_world)
    v_frac = np.abs(((x_world * 1.6 + 0.5) % 1.0) - 0.5)
    v_line = np.exp(-((v_frac / (0.022 * np.maximum(0.4, dy * 1.4))) ** 2))

    frames: list[np.ndarray] = []
    for f_idx in range(BG_LOOP_FRAMES):
        phase = f_idx / BG_LOOP_FRAMES  # 0..1 exact seamless period
        # Scroll horizontal grid lines toward viewer (exact integer cycles = 6)
        z_scroll = (z_depth * 0.75 - phase * 6.0) % 1.0
        h_frac = np.abs(z_scroll - 0.5)
        h_line = np.exp(-((h_frac / 0.032) ** 2))

        grid_intensity = np.maximum(v_line, h_line) * floor_fade
        # Subtle pulse on horizon
        pulse = 0.88 + 0.12 * math.sin(2 * math.pi * phase * 2.0)

        frame = base.copy()
        frame += grid_col * grid_intensity[..., None] * (0.85 * pulse)

        # Darken center slightly for maximum caption legibility
        frame *= vignette

        # Draw drifting particles directly onto frame array
        for i in range(n_particles):
            py = (p_y0[i] - f_idx * p_speed[i]) % h
            px = p_x0[i] + p_amp[i] * math.sin(2 * math.pi * phase + p_phase[i])
            ix, iy = int(px), int(py)
            r = int(p_rad[i] * 2.5) + 2
            x0, x1 = max(0, ix - r), min(w, ix + r + 1)
            y0, y1 = max(0, iy - r), min(h, iy + r + 1)
            if x0 < x1 and y0 < y1:
                gy, gx = np.mgrid[y0:y1, x0:x1]
                d2 = ((gx - px) ** 2 + (gy - py) ** 2) / (p_rad[i] ** 2)
                blob = np.exp(-d2 * 1.3)[..., None] * 0.85
                col = part_a if p_is_a[i] else part_b
                frame[y0:y1, x0:x1] += col * blob

        # Subtle dark tint so text pops violently
        frame = np.clip(frame * 0.78, 0, 255).astype(np.uint8)
        # Upscale 540x960 -> 1080x1920 cleanly
        pil_up = Image.fromarray(frame, mode="RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        frames.append(np.asarray(pil_up, dtype=np.uint8))

    log(f"Background loop ready in {time.time() - t0:.2f}s ({len(frames)} frames @ {WIDTH}x{HEIGHT})")
    return frames


def draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, ...],
    outline: tuple[int, ...] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    for w in words:
        trial = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def render_reddit_card_overlay(spec: dict[str, Any]) -> Image.Image:
    """Render a crisp dark-mode Reddit story banner card (RGBA, 1080x1920)."""
    img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    card_x0, card_y0, card_x1, card_y1 = 70, 195, WIDTH - 70, 545
    # Drop shadow
    shadow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    draw_rounded_rect(sdraw, (card_x0 + 6, card_y0 + 12, card_x1 + 6, card_y1 + 12), 28, (0, 0, 0, 170))
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    img = Image.alpha_composite(img, shadow)
    draw = ImageDraw.Draw(img)

    # Card body
    draw_rounded_rect(
        draw,
        (card_x0, card_y0, card_x1, card_y1),
        28,
        fill=(22, 24, 30, 242),
        outline=(255, 69, 0, 220),
        width=4,
    )

    # Orange Reddit-style icon circle
    cx, cy, r = card_x0 + 52, card_y0 + 52, 26
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 69, 0, 255))
    icon_font = find_font(BOLD_DISPLAY_FONTS, 28)
    draw.text((cx, cy), "r/", font=icon_font, fill=(255, 255, 255, 255), anchor="mm")

    meta_font = find_font(UI_BOLD_FONTS, 28)
    sub_font = find_font(UI_REG_FONTS, 24)
    title_font = find_font(UI_BOLD_FONTS, 38)
    pill_font = find_font(UI_BOLD_FONTS, 25)

    subreddit = spec.get("subreddit", "r/programming")
    post_age = spec.get("post_age", "3h ago")
    author = spec.get("author", "u/dev_founder")
    upvotes = spec.get("upvotes", "4.2k")
    comments = spec.get("comments", "618")

    draw.text((card_x0 + 96, card_y0 + 30), f"{subreddit}  •  {post_age}", font=meta_font, fill=(245, 245, 250, 255))
    draw.text((card_x0 + 96, card_y0 + 64), f"Posted by {author}", font=sub_font, fill=(165, 172, 188, 255))

    # Story title
    title_lines = wrap_text(draw, spec["title"], title_font, (card_x1 - card_x0) - 72)[:3]
    ty = card_y0 + 112
    for line in title_lines:
        draw.text((card_x0 + 36, ty), line, font=title_font, fill=(255, 255, 255, 255))
        ty += 48

    # Bottom engagement pills (vector icons — zero missing-glyph boxes!)
    py0, py1 = card_y1 - 68, card_y1 - 22
    pmid = (py0 + py1) // 2
    # Upvote pill
    draw_rounded_rect(draw, (card_x0 + 36, py0, card_x0 + 210, py1), 22, fill=(42, 46, 58, 255))
    draw.polygon(
        [(card_x0 + 74, pmid - 8), (card_x0 + 64, pmid + 7), (card_x0 + 84, pmid + 7)],
        fill=(255, 110, 55, 255),
    )
    draw.text((card_x0 + 132, pmid), f"{upvotes}", font=pill_font, fill=(255, 110, 55, 255), anchor="mm")

    # Comments pill with vector speech bubble
    draw_rounded_rect(draw, (card_x0 + 228, py0, card_x0 + 402, py1), 22, fill=(42, 46, 58, 255))
    bx, by = card_x0 + 272, pmid - 1
    draw.rounded_rectangle((bx - 12, by - 9, bx + 12, by + 6), radius=5, outline=(215, 222, 235, 255), width=3)
    draw.polygon([(bx - 6, by + 6), (bx - 10, by + 12), (bx + 1, by + 6)], fill=(215, 222, 235, 255))
    draw.text((card_x0 + 332, pmid), f"{comments}", font=pill_font, fill=(215, 222, 235, 255), anchor="mm")

    # Share pill with vector share arrow
    draw_rounded_rect(draw, (card_x0 + 420, py0, card_x0 + 585, py1), 22, fill=(42, 46, 58, 255))
    sx, sy = card_x0 + 458, pmid
    draw.line([(sx - 9, sy + 7), (sx + 8, sy - 7)], fill=(215, 222, 235, 255), width=3)
    draw.line([(sx - 1, sy - 7), (sx + 8, sy - 7), (sx + 8, sy + 2)], fill=(215, 222, 235, 255), width=3)
    draw.text((card_x0 + 518, pmid), "Share", font=pill_font, fill=(215, 222, 235, 255), anchor="mm")

    return img


def render_caption_overlay(
    chunk: CaptionChunk,
    active_word_idx: int,
    theme: dict[str, Any],
    scale: float = 1.0,
) -> Image.Image:
    """
    Render Hormozi/Brainrot centered word-by-word pop captions (RGBA 1080x1920)
    with thick black stroke + hard drop shadow and bright yellow/green active word highlight.
    """
    img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Choose font size dynamically so 2-4 words fit comfortably inside safe width (max 860px)
    max_w = 860
    words_upper = [w.upper() for w in chunk.words]

    # Split into 1 or 2 balanced lines if wide
    font_size = 92
    font = find_font(BOLD_DISPLAY_FONTS, font_size)
    full_str = " ".join(words_upper)
    full_w = draw.textbbox((0, 0), full_str, font=font, stroke_width=10)[2]

    if full_w <= max_w:
        lines_idx = [list(range(len(words_upper)))]
    else:
        mid = max(1, len(words_upper) // 2)
        lines_idx = [list(range(0, mid)), list(range(mid, len(words_upper)))]
        # Shrink font if either line still exceeds max_w
        while font_size > 60:
            font = find_font(BOLD_DISPLAY_FONTS, font_size)
            widest = max(
                draw.textbbox((0, 0), " ".join(words_upper[i] for i in ln), font=font, stroke_width=9)[2]
                for ln in lines_idx
            )
            if widest <= max_w:
                break
            font_size -= 4

    stroke_w = max(8, font_size // 9)
    line_gap = int(font_size * 1.24)
    center_y = 970  # Safe dead-center vertical zone (clear of top card & bottom YT chrome)

    accent_col = (
        theme["accent_primary"] if chunk.highlight_color_idx == 0 else theme["accent_secondary"]
    )

    total_h = line_gap * len(lines_idx)
    start_y = center_y - total_h // 2 + font_size // 2

    # Draw onto a tight canvas if scaling for pop-in animation
    for li, idx_list in enumerate(lines_idx):
        y = start_y + li * line_gap
        # Measure each word + space for exact horizontal centering
        space_w = draw.textbbox((0, 0), " ", font=font)[2]
        word_widths = [
            draw.textbbox((0, 0), words_upper[wi], font=font, stroke_width=stroke_w)[2]
            for wi in idx_list
        ]
        line_w = sum(word_widths) + space_w * max(0, len(idx_list) - 1)
        cur_x = (WIDTH - line_w) // 2

        for wi, ww in zip(idx_list, word_widths):
            word_txt = words_upper[wi]
            is_active = wi == active_word_idx
            is_money_or_num = bool(re.search(r"[\$%\d]", word_txt))
            if is_active:
                fill = (*accent_col, 255)
            elif is_money_or_num:
                fill = (*theme["accent_secondary"], 255)
            else:
                fill = (255, 255, 255, 255)

            # Hard drop shadow
            draw.text(
                (cur_x + 7, y + 9),
                word_txt,
                font=font,
                fill=(0, 0, 0, 225),
                stroke_width=stroke_w,
                stroke_fill=(0, 0, 0, 225),
                anchor="lm",
            )
            # Main stroked text
            draw.text(
                (cur_x, y),
                word_txt,
                font=font,
                fill=fill,
                stroke_width=stroke_w,
                stroke_fill=(0, 0, 0, 255),
                anchor="lm",
            )
            cur_x += ww + space_w

    if abs(scale - 1.0) > 0.005:
        nw, nh = int(WIDTH * scale), int(HEIGHT * scale)
        scaled = img.resize((nw, nh), Image.Resampling.BILINEAR)
        out = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        ox = (WIDTH - nw) // 2
        oy = (HEIGHT - nh) // 2
        out.paste(scaled, (ox, oy))
        return out

    return img


def render_cta_endcard_overlay(spec: dict[str, Any], theme: dict[str, Any], pulse: float) -> Image.Image:
    """Render a crisp 6-second SaaS Product Payoff & CTA End-Card (RGBA 1080x1920)."""
    img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Dark backdrop veil (~72% opacity) over gameplay/grid so CTA pops cleanly
    draw.rectangle((0, 0, WIDTH, HEIGHT), fill=(6, 8, 18, 184))

    cx0, cy0, cx1, cy1 = 72, 370, WIDTH - 72, 1390
    glow_col = theme["url_glow"]
    border_alpha = int(170 + 85 * pulse)

    # Outer card
    draw_rounded_rect(
        draw,
        (cx0, cy0, cx1, cy1),
        38,
        fill=(14, 18, 32, 245),
        outline=(*glow_col, border_alpha),
        width=5,
    )

    # Top product badge pill
    product_tag = spec.get("product_badge", "LIVE NOW • OPEN SOURCE").upper()
    tag_font = find_font(UI_BOLD_FONTS, 30)
    tag_w = draw.textbbox((0, 0), product_tag, font=tag_font)[2] + 64
    tx0 = (WIDTH - tag_w) // 2
    draw_rounded_rect(
        draw,
        (tx0, cy0 + 48, tx0 + tag_w, cy0 + 106),
        29,
        fill=(*theme["badge_bg"], 255),
    )
    draw.text((WIDTH // 2, cy0 + 77), product_tag, font=tag_font, fill=(255, 255, 255, 255), anchor="mm")

    # Huge CTA headline
    hl_font = find_font(BOLD_DISPLAY_FONTS, 64)
    hl_lines = wrap_text(draw, spec["cta_headline"].upper(), hl_font, (cx1 - cx0) - 80)[:2]
    hy = cy0 + 165
    for line in hl_lines:
        draw.text(
            (WIDTH // 2, hy),
            line,
            font=hl_font,
            fill=(255, 255, 255, 255),
            stroke_width=4,
            stroke_fill=(0, 0, 0, 255),
            anchor="mm",
        )
        hy += 78

    # Feature bullets
    bullets: list[str] = spec.get("cta_bullets", [])
    if not bullets and spec.get("cta_subheadline"):
        bullets = [s.strip() for s in spec["cta_subheadline"].split("•") if s.strip()]
    b_font = find_font(UI_BOLD_FONTS, 34)
    by = hy + 36
    for b in bullets[:3]:
        draw_rounded_rect(
            draw,
            (cx0 + 46, by - 32, cx1 - 46, by + 32),
            18,
            fill=(26, 33, 54, 240),
            outline=(70, 88, 125, 160),
            width=2,
        )
        # Vector neon-green checkmark badge
        ck_x, ck_y = cx0 + 84, by
        draw.ellipse((ck_x - 16, ck_y - 16, ck_x + 16, ck_y + 16), fill=(*theme["accent_secondary"], 255))
        draw.line(
            [(ck_x - 8, ck_y + 1), (ck_x - 2, ck_y + 7), (ck_x + 9, ck_y - 7)],
            fill=(10, 14, 22, 255),
            width=4,
            joint="curve",
        )
        draw.text((cx0 + 116, by), b, font=b_font, fill=(235, 245, 255, 255), anchor="lm")
        by += 82

    # Glowing live URL box
    url_y0 = by + 26
    url_y1 = url_y0 + 124
    draw_rounded_rect(
        draw,
        (cx0 + 46, url_y0, cx1 - 46, url_y1),
        24,
        fill=(8, 12, 24, 255),
        outline=(*glow_col, int(190 + 65 * pulse)),
        width=6,
    )
    url_font = find_font(MONO_BOLD_FONTS, 48)
    url_text = spec["cta_url"]
    while draw.textbbox((0, 0), url_text, font=url_font)[2] > (cx1 - cx0) - 140:
        url_font = find_font(MONO_BOLD_FONTS, url_font.size - 3)
    draw.text(
        (WIDTH // 2, (url_y0 + url_y1) // 2),
        url_text,
        font=url_font,
        fill=(*theme["accent_primary"], 255),
        anchor="mm",
    )

    # Price badge pill
    price_y0 = url_y1 + 34
    price_y1 = price_y0 + 78
    price_text = spec.get("price_badge", "FREE + $15/mo PRO").upper()
    p_font = find_font(BOLD_DISPLAY_FONTS, 38)
    pw = draw.textbbox((0, 0), price_text, font=p_font)[2] + 76
    px0 = (WIDTH - pw) // 2
    draw_rounded_rect(
        draw,
        (px0, price_y0, px0 + pw, price_y1),
        39,
        fill=(*theme["accent_secondary"], 255),
    )
    draw.text((WIDTH // 2, (price_y0 + price_y1) // 2), price_text, font=p_font, fill=(10, 14, 22, 255), anchor="mm")

    # Footer CTA
    footer = spec.get("cta_footer", "Free tier + Open Source — Link in bio / description")
    f_font = find_font(UI_BOLD_FONTS, 30)
    f_lines = wrap_text(draw, footer, f_font, (cx1 - cx0) - 90)[:2]
    fy = price_y1 + 52
    for fl in f_lines:
        draw.text((WIDTH // 2, fy), fl, font=f_font, fill=(215, 225, 245, 255), anchor="mm")
        fy += 42

    return img


def composite_rgba_onto_rgb(bg_rgb: np.ndarray, overlay_rgba: Image.Image) -> np.ndarray:
    ov = np.asarray(overlay_rgba, dtype=np.uint8)
    alpha = ov[:, :, 3:4].astype(np.float32) / 255.0
    out = bg_rgb.astype(np.float32) * (1.0 - alpha) + ov[:, :, :3].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def read_exact(stream: Any, nbytes: int) -> bytes:
    """Read exactly nbytes from a binary stream, handling partial pipe reads."""
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def resolve_bg_video_path(bg_video: str | None, script_dir: Path | None = None) -> Path | None:
    if not bg_video:
        return None
    p = Path(bg_video).expanduser()
    if p.is_absolute() and p.exists():
        return p
    if p.exists():
        return p.resolve()
    if script_dir is not None:
        cand = (script_dir / p).resolve()
        if cand.exists():
            return cand
    repo_cand = (Path(__file__).resolve().parent / p).resolve()
    if repo_cand.exists():
        return repo_cand
    raise FileNotFoundError(f"Background video not found: {bg_video}")


def detect_active_crop(bg_video_path: Path) -> str | None:
    """Detect baked-in black pillarboxes/letterboxes via a fast 0.5s ffmpeg cropdetect pass."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-ss",
            "5",
            "-i",
            str(bg_video_path),
            "-t",
            "0.5",
            "-vf",
            "cropdetect=24:2:0",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    matches = re.findall(r"crop=(\d+:\d+:\d+:\d+)", proc.stderr)
    if not matches:
        return None
    crop_spec = matches[-1]
    cw, ch, cx, cy = [int(x) for x in crop_spec.split(":")]
    # Only apply if valid non-trivial active area
    if cw >= 240 and ch >= 360 and (cx > 4 or cy > 4):
        log(f"Auto-detected active gameplay crop for {bg_video_path.name}: crop={crop_spec}")
        return f"crop={crop_spec}"
    return None


def start_bg_video_reader(bg_video_path: Path, bg_offset: float) -> subprocess.Popen[bytes]:
    """
    Stream looped, 1080x1920 30fps RGB24 gameplay frames from a background MP4,
    auto-stripping any baked-in black pillarboxes, with a subtle dark scrim + vivid saturation boost.
    """
    vf_parts: list[str] = []
    active_crop = detect_active_crop(bg_video_path)
    if active_crop:
        vf_parts.append(active_crop)
    vf_parts.extend(
        [
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase",
            f"crop={WIDTH}:{HEIGHT}",
            f"fps={FPS}",
            "eq=brightness=-0.06:saturation=1.14",
            "drawbox=x=0:y=0:w=iw:h=ih:color=black@0.16:t=fill",
        ]
    )
    vf = ",".join(vf_parts)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-stream_loop",
        "-1",
        "-ss",
        f"{max(0.0, bg_offset):.3f}",
        "-i",
        str(bg_video_path),
        "-an",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    log(f"Starting gameplay BG reader: {bg_video_path.name} (offset={bg_offset:.1f}s)")
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=WIDTH * HEIGHT * 3 * 2,
    )


def render_video(
    spec: dict[str, Any],
    output_path: Path,
    qa_dir: Path | None = None,
    bg_video: Path | None = None,
    bg_offset: float = 0.0,
) -> dict[str, Any]:
    t_start = time.time()
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if qa_dir is not None:
        qa_dir = qa_dir.expanduser().resolve()
        qa_dir.mkdir(parents=True, exist_ok=True)

    theme_name = spec.get("theme", "cyber_red")
    theme = THEMES.get(theme_name, THEMES["cyber_red"])

    with tempfile.TemporaryDirectory(prefix="saas_short_") as tmp:
        workdir = Path(tmp)
        log(f"Working directory: {workdir}")

        # 1. Build voiceover + synth bed + -14 LUFS audio
        audio_wav, chunks, cta_start, total_dur = build_voiceover_and_timings(spec, workdir)
        total_frames = int(math.ceil(total_dur * FPS))

        # 2. Prepare background: real gameplay video stream OR procedural synthwave fallback
        bg_loop: list[np.ndarray] | None = None
        bg_proc: subprocess.Popen[bytes] | None = None
        if bg_video is not None:
            bg_proc = start_bg_video_reader(bg_video, bg_offset)
        else:
            bg_loop = generate_background_loop(theme_name)

        # 3. Pre-render static/reusable overlays
        log("Pre-rendering Reddit hook card, kinetic captions, and CTA end-card...")
        reddit_card = render_reddit_card_overlay(spec)

        # Cache rendered caption images keyed by (chunk_idx, active_word_idx, pop_step)
        caption_cache: dict[tuple[int, int, int], Image.Image] = {}

        # Pre-render 15 pulse phases for the CTA end-card
        cta_phases = [
            render_cta_endcard_overlay(spec, theme, 0.5 + 0.5 * math.sin(2 * math.pi * i / 15.0))
            for i in range(15)
        ]

        # Choose 3 QA keyframe indices: hook+Reddit card (~1.6s), mid-story caption (~50%), CTA end-card (cta_start+2.0s)
        qa_targets = {
            int(1.6 * FPS): "hook_reddit",
            int((cta_start * 0.52) * FPS): "mid_caption",
            min(total_frames - 5, int((cta_start + 2.0) * FPS)): "cta_endcard",
        }
        stem = output_path.stem

        # 4. Stream raw RGB24 frames into ffmpeg H.264 encoder
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(audio_wav),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_path),
        ]
        log(f"Starting ffmpeg encode -> {output_path} ({total_frames} frames @ {FPS}fps, {total_dur:.2f}s)")
        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None

        frame_nbytes = WIDTH * HEIGHT * 3
        chunk_cursor = 0
        reddit_show_end = 4.0

        try:
            for f_idx in range(total_frames):
                t = f_idx / FPS
                if bg_proc is not None:
                    assert bg_proc.stdout is not None
                    raw = read_exact(bg_proc.stdout, frame_nbytes)
                    if len(raw) < frame_nbytes:
                        bg_err = bg_proc.stderr.read().decode("utf-8", errors="replace") if bg_proc.stderr else ""
                        raise RuntimeError(
                            f"Background video stream ended early at frame {f_idx}/{total_frames}: {bg_err}"
                        )
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3)).copy()
                else:
                    assert bg_loop is not None
                    frame = bg_loop[f_idx % BG_LOOP_FRAMES].copy()

                if t < cta_start:
                    # Top-banner Reddit story card during first 4.0s
                    if t < reddit_show_end:
                        if t < 0.30:
                            # Smooth slide-in from top
                            ease = 1.0 - (1.0 - t / 0.30) ** 3
                            y_off = int((1.0 - ease) * -280)
                            shifted = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                            shifted.paste(reddit_card, (0, y_off))
                            frame = composite_rgba_onto_rgb(frame, shifted)
                        elif t > reddit_show_end - 0.35:
                            fade = max(0.0, (reddit_show_end - t) / 0.35)
                            faded = reddit_card.copy()
                            r_ch, g_ch, b_ch, a_ch = faded.split()
                            a_ch = a_ch.point(lambda p: int(p * fade))
                            faded = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))
                            frame = composite_rgba_onto_rgb(frame, faded)
                        else:
                            frame = composite_rgba_onto_rgb(frame, reddit_card)

                    # Advance caption cursor
                    while chunk_cursor < len(chunks) and t >= chunks[chunk_cursor].end:
                        chunk_cursor += 1
                    if chunk_cursor < len(chunks) and chunks[chunk_cursor].start <= t < chunks[chunk_cursor].end:
                        ch = chunks[chunk_cursor]
                        # Determine active word index
                        active_w = 0
                        for wi, (ws, we) in enumerate(ch.word_times):
                            if ws <= t <= we:
                                active_w = wi
                                break
                            if t > we:
                                active_w = wi
                        # Kinetic pop-in over first 3 frames
                        age_frames = int((t - ch.start) * FPS)
                        pop_step = min(3, max(0, age_frames))
                        scale = 1.0 + (3 - pop_step) * 0.04
                        key = (chunk_cursor, active_w, pop_step)
                        if key not in caption_cache:
                            caption_cache[key] = render_caption_overlay(ch, active_w, theme, scale=scale)
                        frame = composite_rgba_onto_rgb(frame, caption_cache[key])

                    # Subtle neon progress bar at y=1560 (above YT Shorts bottom overlay)
                    prog = min(1.0, max(0.0, t / max(0.1, cta_start)))
                    bar_x0, bar_x1, bar_y0, bar_y1 = 110, WIDTH - 110, 1558, 1568
                    frame[bar_y0:bar_y1, bar_x0:bar_x1] = (35, 42, 62)
                    fill_x1 = bar_x0 + int((bar_x1 - bar_x0) * prog)
                    if fill_x1 > bar_x0:
                        frame[bar_y0:bar_y1, bar_x0:fill_x1] = theme["accent_primary"]
                else:
                    # 6-second CTA end-card
                    cta_age = t - cta_start
                    pulse_idx = int((cta_age * FPS) // 2) % len(cta_phases)
                    frame = composite_rgba_onto_rgb(frame, cta_phases[pulse_idx])

                if qa_dir is not None and f_idx in qa_targets:
                    tag = qa_targets[f_idx]
                    qa_path = qa_dir / f"{stem}_{tag}.png"
                    Image.fromarray(frame, mode="RGB").save(qa_path)
                    log(f"Saved QA keyframe: {qa_path} (t={t:.2f}s)")

                proc.stdin.write(frame.tobytes())

                if (f_idx + 1) % 300 == 0 or f_idx + 1 == total_frames:
                    elapsed = time.time() - t_start
                    pct = 100.0 * (f_idx + 1) / total_frames
                    log(f"Encoded {f_idx + 1}/{total_frames} frames ({pct:.1f}%) | elapsed={elapsed:.1f}s")
        finally:
            if bg_proc is not None:
                if bg_proc.stdout:
                    bg_proc.stdout.close()
                bg_proc.terminate()
                try:
                    bg_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    bg_proc.kill()
                    bg_proc.wait()

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            log(f"ffmpeg failed rc={rc}\n{stderr_out}")
            raise RuntimeError(f"ffmpeg encoding failed with rc={rc}")

    size_bytes = output_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    log(f"DONE -> {output_path} ({size_mb:.2f} MB, {size_bytes:,} bytes) in {time.time() - t_start:.1f}s")
    return {"output": str(output_path), "size_bytes": size_bytes, "size_mb": round(size_mb, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Viral 9:16 SaaS Shorts Video Pipeline")
    parser.add_argument("--script", required=True, help="Path to JSON script file")
    parser.add_argument("--output", required=True, help="Output MP4 file path")
    parser.add_argument("--qa-dir", default=None, help="Optional directory to save QA keyframe PNGs")
    parser.add_argument("--bg-video", default=None, help="Optional background gameplay MP4 (overrides JSON bg_video)")
    parser.add_argument(
        "--bg-offset",
        type=float,
        default=None,
        help="Start offset in seconds into background video (overrides JSON bg_offset, default 0.0)",
    )
    args = parser.parse_args()

    script_path = Path(args.script).expanduser().resolve()
    log(f"Loading script: {script_path}")
    with open(script_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    raw_bg = args.bg_video if args.bg_video is not None else spec.get("bg_video")
    bg_video = resolve_bg_video_path(raw_bg, script_dir=script_path.parent)
    if args.bg_offset is not None:
        bg_offset = float(args.bg_offset)
    elif "bg_offset" in spec and spec["bg_offset"] is not None:
        bg_offset = float(spec["bg_offset"])
    else:
        bg_offset = 0.0

    qa_dir = Path(args.qa_dir) if args.qa_dir else None
    render_video(spec, Path(args.output), qa_dir=qa_dir, bg_video=bg_video, bg_offset=bg_offset)


if __name__ == "__main__":
    main()
