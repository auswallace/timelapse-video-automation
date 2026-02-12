# AI Construction Time-Lapse Video Pipeline

Fully automated pipeline that generates viral construction time-lapse videos using AI. Turns 103 manual steps into a single command.

## What It Does

1. **Claude API** generates all image + video prompts as structured JSON
2. **WaveSpeed API (Nano Banana Pro)** generates 6 sequential exterior construction images with reference chaining
3. **WaveSpeed API (Veo 3.1 I2V)** animates image pairs into 5 videos using first/last frame interpolation
4. **FFmpeg** stitches clips together and mixes in background music

## The 6 Construction Stages

| Image | Stage | Description |
|-------|-------|-------------|
| 1 | Raw Land | Untouched natural terrain, no construction |
| 2 | Land Clearing | Bulldozers, excavation, soil exposed |
| 3 | Foundation | Concrete, rebar, structural base emerging |
| 4 | Mid Construction | Building mostly formed, scaffolding, cranes |
| 5 | Completed | Clean exterior finish, no occupancy |
| 6 | Activated | Landscaping, vehicles, people, lights on |

All images are **exterior drone-level shots** with a fixed camera position throughout.

## Prerequisites

- Python 3.8+
- FFmpeg installed (`sudo apt install ffmpeg` or `brew install ffmpeg`)
- [Anthropic API key](https://console.anthropic.com/)
- [WaveSpeed API key](https://wavespeed.ai/settings/api-keys)

## Setup

```bash
# Clone / copy the files
cd construction-timelapse-pipeline

# Install dependencies
pip install -r requirements.txt

# Set API keys
export ANTHROPIC_API_KEY="sk-ant-xxxxx"
export WAVESPEED_API_KEY="ws-xxxxx"
```

## Usage

### Single Video
```bash
# Auto-pick a dramatic structure
python pipeline.py

# Specify what to build
python pipeline.py --structure "luxury beachfront resort villa"

# Add background music
python pipeline.py --structure "modern loft apartment" --music ./track.mp3

# Generate for YouTube Shorts / TikTok / Reels (9:16)
python pipeline.py --structure "zen garden" --shorts

# Dry run (prompts only, no image/video generation)
python pipeline.py --dry-run --structure "zen garden"
```

### Resume from Failure
```bash
# If a run fails mid-way, resume without re-generating completed steps
python pipeline.py --resume

# Force a completely fresh start
python pipeline.py --fresh --structure "skyscraper"
```

### Batch Mode (Multiple Videos)
```bash
# Generate 10 videos from a list
python pipeline.py --batch batch_structures.json

# With music
python pipeline.py --batch batch_structures.json --music ./track.mp3
```

### Cost Estimate
```bash
python pipeline.py --estimate
```

### View Run History
```bash
python pipeline.py --catalog
```

## Output Structure

Each pipeline run creates an isolated directory with all assets. Final videos are also copied to a central `library/` folder for easy browsing/uploading.

```
output/
├── runs/
│   ├── luxury-beachfront-resort-villa/
│   │   ├── images/
│   │   │   ├── 1_raw_land.png
│   │   │   ├── 2_land_clearing.png
│   │   │   ├── 3_foundation.png
│   │   │   ├── 4_mid_construction.png
│   │   │   ├── 5_completed_unfurnished.png
│   │   │   └── 6_completed_activated.png
│   │   ├── clips/
│   │   │   ├── 1_raw_land_to_land_clearing.mp4
│   │   │   ├── 2_land_clearing_to_foundation.mp4
│   │   │   ├── 3_foundation_to_mid_construction.mp4
│   │   │   ├── 4_mid_construction_to_completed_unfurnished.mp4
│   │   │   └── 5_completed_unfurnished_to_completed_activated.mp4
│   │   ├── debug/
│   │   │   ├── claude_raw_response.txt
│   │   │   └── submit_*.json
│   │   ├── final.mp4
│   │   ├── prompts.json
│   │   └── state.json
│   └── modern-japanese-zen-garden/
│       └── ...
├── library/
│   ├── luxury-beachfront-resort-villa.mp4
│   └── modern-japanese-zen-garden.mp4
└── catalog.json
```

Re-running the same structure creates `luxury-beachfront-resort-villa_2/`, `_3`, etc.

## Cost Per Video

| Component | Unit Cost | Qty | Total |
|-----------|-----------|-----|-------|
| Claude Sonnet (prompts) | ~$0.05 | 1 | $0.05 |
| Nano Banana Pro (images) | ~$0.14 | 6 | $0.84 |
| Veo 3.1 I2V (videos) | ~$3.20 | 5 | $16.00 |
| **Total** | | | **~$16.89** |

> **Note:** Veo 3.1 is premium. For cheaper runs, swap to Kling 3.0 (~$0.50/clip) or Wan FLF2V. See "Swapping Models" below.

## Swapping Video Models (Cost Optimization)

Edit `VIDEO_MODEL` in `pipeline.py`:

```python
# Premium quality (default) — $3.20/clip
VIDEO_MODEL = "google/veo3.1/image-to-video"

# Mid-tier — ~$1.00/clip
VIDEO_MODEL = "kuaishou/kling-3.0-standard/image-to-video"

# Budget — ~$0.20/clip (lower quality)
VIDEO_MODEL = "wavespeed-ai/wan-flf2v"  # First-last-frame specialist
```

## Background Music Options

1. **Pre-built library** (recommended): Download royalty-free tracks and pass via `--music`
2. **Suno AI**: Generate tracks at [suno.com](https://suno.com), download, pass via `--music`
3. **ACE-Step via WaveSpeed**: The pipeline could be extended to use `wavespeed-ai/ace-step-1.5` for music generation

## Key Design Decisions

- **Reference chaining**: Each image uses the previous as a reference via the Nano Banana Edit endpoint, ensuring consistent drone camera angle, lighting, and scene across all 6 images
- **First/last frame interpolation**: Veo 3.1's `last_image` parameter ensures smooth transitions with no hallucinated content — the AI only fills in the motion between two known states
- **Exterior drone viewpoint**: All images maintain a fixed drone-level perspective showing the full building from the same angle — no interior shots, no camera movement
- **No dialogue suffix**: Every video prompt is appended with "no dialogue, no background music, no voiceover" to keep the output clean for our own audio mixing
- **JSON output**: Claude returns structured JSON, not conversational text, making the output directly parseable without regex hacks
- **Resume capability**: State is saved after every image and video generation, so failures don't waste already-completed work

## Extending the Pipeline

### Add upload to YouTube/TikTok
The pipeline outputs a ready-to-upload MP4. Add upload via:
- [YouTube Data API v3](https://developers.google.com/youtube/v3)
- [TikTok Content Posting API](https://developers.tiktok.com/doc/content-posting-api-get-started)

### Schedule with cron
```bash
# Generate and upload a new video every day at 9am
0 9 * * * cd /path/to/pipeline && python pipeline.py --batch daily_structures.json
```

### Use with n8n or Airflow
WaveSpeed has an [n8n integration](https://wavespeed.ai/docs/n8n-integration) for no-code orchestration.
