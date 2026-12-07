# SaaS Shorts Video Pipeline (9:16 Viral YouTube Shorts / TikTok / Reels)

A reusable, 1-command Python + FFmpeg pipeline that turns a simple JSON script into a **1080×1920 vertical 9:16 H.264 (`yuv420p`, 30fps) + `-14 LUFS` stereo AAC MP4** (`+faststart`) in the **Reddit Dev-Horror-Story / Hormozi Kinetic-Caption** style.

## Features
- **100% Original Procedural Kinetic Background:** Seamless 30fps synthwave cyber-grid, horizon aurora, retro sun, and floating neon particles (zero stock footage, zero copyright strikes).
- **Tight Zero-Dead-Air Voiceover:** Uses macOS `say` (configurable voice & 195–210 WPM speed), trims silence per beat, mixes a subtle copyright-free procedural synth bass bed, and runs 2-pass EBU R128 `loudnorm` to **`-14 LUFS`** stereo AAC (`48 kHz`, `192 kbps`).
- **Hormozi / Brainrot Word-by-Word Pop Captions:** Bold centered uppercase captions (2–4 words per beat, thick black stroke + hard drop shadow, bright yellow/green active-word highlights, kinetic pop-in scale) synced tightly to voiceover timing.
- **Scroll-Stopping Reddit Story Card:** Dark-mode Reddit card (`r/programming · 3h ago`) slides in during the first 4 seconds.
- **6-Second Product Payoff & CTA End-Card:** High-contrast card with feature bullets, glowing live URL box, price badge, and open-source/free-tier callout.

## Requirements
- macOS (for `say` TTS)
- `ffmpeg` & `ffprobe` (`brew install ffmpeg`)
- Python 3.10+ with `pillow` and `numpy` (`pip install -r requirements.txt`)

## Quick Start

```bash
python3 -u generate_short.py \
  --script scripts/short_1_agentshield.json \
  --output ~/Downloads/short_1_agentshield_3am_bill.mp4 \
  --qa-dir qa/
```

## JSON Script Schema

```json
{
  "title": "Reddit card headline shown in the first 4 seconds",
  "subreddit": "r/programming",
  "post_age": "3h ago",
  "author": "u/sleepdeprived_dev",
  "upvotes": "4.2k",
  "comments": "618",
  "hook": "Opening hook sentence read aloud first.",
  "beats": [
    "Short punchy beat 1.",
    "Short punchy beat 2."
  ],
  "cta_voiceover": "Spoken CTA narration.",
  "product_badge": "AGENTSHIELD PROXY",
  "cta_headline": "KILL RUNAWAY AI BILLS",
  "cta_bullets": [
    "1-line baseURL drop-in proxy",
    "Hard $ kill-switch in 200ms",
    "SQLite cache saves 40% tokens"
  ],
  "cta_url": "agentshield.iafri.com",
  "price_badge": "FREE + $15/mo PRO",
  "cta_footer": "Free tier + Open Source — Link in bio / description",
  "voice": "Daniel",
  "rate": 204,
  "theme": "cyber_red"
}
```

Available themes: `cyber_red`, `cyber_emerald`.
