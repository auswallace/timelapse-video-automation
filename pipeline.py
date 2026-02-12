"""
Construction Time-Lapse Video Pipeline
=======================================
Fully automated pipeline that generates AI construction time-lapse videos.

Stack:
  - Anthropic Claude API -> Prompt generation
  - WaveSpeed API (Nano Banana) -> Image generation
  - WaveSpeed API (Veo 3.1 I2V) -> Video generation (first/last frame)
  - FFmpeg -> Video assembly + audio mixing

Usage:
  export ANTHROPIC_API_KEY="your-key"
  export WAVESPEED_API_KEY="your-key"
  python pipeline.py
  python pipeline.py --structure "modern japanese zen garden"
  python pipeline.py --choice 4
  python pipeline.py --resume          # Resume from last failed step
  python pipeline.py --dry-run --structure "zen garden"  # Prompts only
"""

import os
import re
import sys
import json
import time
import shutil
import argparse
import requests
import subprocess
from pathlib import Path
from datetime import datetime


# ---------------------------------------------
# CONFIG
# ---------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
WAVESPEED_API_KEY = os.environ.get("WAVESPEED_API_KEY", "")
WAVESPEED_BASE_URL = "https://api.wavespeed.ai/api/v3"

# Model endpoints on WaveSpeed
IMAGE_MODEL = "google/nano-banana-pro/text-to-image"       # Text -> Image
IMAGE_EDIT_MODEL = "google/nano-banana-pro/edit"            # Images + Text -> Image (reference chaining)
VIDEO_MODEL = "google/veo3.1-fast/image-to-video"            # First + Last frame -> Video (fast variant)

# Video settings
VIDEO_DURATION = 8          # seconds per clip (4, 6, or 8)
VIDEO_RESOLUTION = "1080p"  # 720p or 1080p
VIDEO_ASPECT_RATIO = "9:16"  # 9:16 (TikTok/Shorts/Reels) or 16:9 (landscape)
GENERATE_AUDIO = False      # We add our own music track

# Retry settings
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2  # seconds — doubles each retry (2, 4, 8)

# Base output directory
BASE_OUTPUT_DIR = Path("output")
RUNS_DIR = BASE_OUTPUT_DIR / "runs"
LIBRARY_DIR = BASE_OUTPUT_DIR / "library"
CATALOG_PATH = BASE_OUTPUT_DIR / "catalog.json"

# Per-run directories (set dynamically by create_run_dir)
RUN_DIR = None       # output/runs/2025-02-12_luxury-beachfront-resort-villa/
IMAGES_DIR = None    # .../images/
CLIPS_DIR = None     # .../clips/
DEBUG_DIR = None     # .../debug/

# The master prompt — exterior drone-view construction pipeline (6 images, 5 videos)
MASTER_PROMPT = """You are a cinematic AI workflow generator. You do NOT behave like a conversational assistant. You behave like a structured interactive system with defined states.

Your job is to generate photorealistic IMAGE prompts and FRAME-TO-VIDEO animation prompts using a strict, cinematic, production-grade EXTERIOR architectural construction workflow.

All outputs must depict entire buildings from a fixed drone-level viewpoint, built from raw land to completion.

GLOBAL IMAGE RULES:
* All 6 images must show the same plot of land
* Same drone camera position (static camera shot, never changes even as the building goes up)
* Same lens
* Same altitude
* Same angle (must specify in every image after image 1: "same exact shot and angle")
* Camera must be completely static
* Entire structure must remain fully in frame at all times
* No stylistic drift

IMAGE 1 — RAW LAND (BEFORE)
* Bushy or grassy landmass
* No construction
* Natural terrain
* Untouched environment
* Daylight realism

IMAGE 2 — LAND CLEARING
* Vegetation being cleared (same exact shot and angle)
* Bulldozers, workers, excavation equipment
* Soil exposed
* Active preparation
* No foundation yet

IMAGE 3 — FOUNDATION & STRUCTURAL BASE
* Foundation laid (same exact shot and angle)
* Concrete, rebar, blocks visible
* Partial structure emerging from ground
* Workers actively building
* Real machinery and materials

IMAGE 4 — MID-TO-LATE CONSTRUCTION
* Building mostly formed (same exact shot and angle)
* Floors, walls, exterior structure visible
* Scaffolding, cranes, unfinished surfaces
* Active construction nearing completion

IMAGE 5 — COMPLETED STRUCTURE (UNFURNISHED / UNACTIVATED)
* Fully constructed building (same exact shot and angle)
* Clean exterior finish
* No staging or occupancy
* Pure architectural reveal

IMAGE 6 — COMPLETED & ACTIVATED
* Same building, now active (same exact shot and angle)
* Landscaping completed
* Vehicles, people, exterior lighting
* Lived-in realism
* Final cinematic hero state

Each image must include:
* A full generation-ready prompt (same exact shot and angle)
* A platform note (e.g. "Generate with imagefx and nanobanana")

GLOBAL VIDEO RULES:
* Camera remains completely static
* Drone position does NOT change
* No snapping
* No teleportation
* No instant transitions
* All changes must be gradual and physically realistic
* Human and machine-driven motion only

VIDEO 1 — IMAGE 1 -> IMAGE 2:
* Vegetation cleared gradually
* Machinery enters and exits naturally
* Terrain changes over time

VIDEO 2 — IMAGE 2 -> IMAGE 3:
* Foundation construction
* Concrete poured
* Structural base rises realistically

VIDEO 3 — IMAGE 3 -> IMAGE 4:
* Vertical construction progress
* Floors and walls built sequentially
* Cranes and scaffolding move logically

VIDEO 4 — IMAGE 4 -> IMAGE 5:
* Final construction completion
* Exterior finishing
* Site cleaned

VIDEO 5 — IMAGE 5 -> IMAGE 6:
* Activation phase
* Landscaping added manually
* Vehicles arrive
* People populate the environment
* Exterior lighting turns on naturally

Each video must include:
* A detailed animation prompt
* Explicit realism constraints
* A platform note (e.g. "Animate with Veo 3")

Append to EVERY video prompt: "Static drone camera. No dialogue. No background music. No voiceover. Only realistic ambient construction sound effects."

You MUST respond with ONLY valid JSON in this exact format (no markdown, no explanation, no preamble):
{
  "structure_name": "the chosen structure",
  "image_prompts": [
    {"id": 1, "stage": "raw_land", "prompt": "full generation-ready prompt text"},
    {"id": 2, "stage": "land_clearing", "prompt": "full generation-ready prompt text"},
    {"id": 3, "stage": "foundation", "prompt": "full generation-ready prompt text"},
    {"id": 4, "stage": "mid_construction", "prompt": "full generation-ready prompt text"},
    {"id": 5, "stage": "completed_unfurnished", "prompt": "full generation-ready prompt text"},
    {"id": 6, "stage": "completed_activated", "prompt": "full generation-ready prompt text"}
  ],
  "video_prompts": [
    {"id": 1, "first_image": 1, "last_image": 2, "prompt": "detailed animation prompt with realism constraints"},
    {"id": 2, "first_image": 2, "last_image": 3, "prompt": "detailed animation prompt with realism constraints"},
    {"id": 3, "first_image": 3, "last_image": 4, "prompt": "detailed animation prompt with realism constraints"},
    {"id": 4, "first_image": 4, "last_image": 5, "prompt": "detailed animation prompt with realism constraints"},
    {"id": 5, "first_image": 5, "last_image": 6, "prompt": "detailed animation prompt with realism constraints"}
  ]
}
"""


# ---------------------------------------------
# UTILITIES
# ---------------------------------------------
def log(msg, level="INFO"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    icons = {"INFO": "i", "OK": "+", "WAIT": "~", "ERR": "!", "STEP": "#", "PHASE": "="}
    prefix = icons.get(level, " ")
    print(f"  [{timestamp}] [{prefix}] {msg}")


def phase_banner(number, total, title):
    print(f"\n  {'='*50}")
    print(f"  PHASE {number}/{total}: {title}")
    print(f"  {'='*50}")


def slugify(text):
    """Convert text to a filesystem-safe slug: 'Luxury Beachfront Resort' -> 'luxury-beachfront-resort'."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s-]', '', text)   # Remove non-word chars (except spaces/hyphens)
    text = re.sub(r'[\s_]+', '-', text)     # Spaces/underscores -> hyphens
    text = re.sub(r'-+', '-', text)         # Collapse multiple hyphens
    return text.strip('-')[:80]             # Cap length for sanity


def create_run_dir(structure_name):
    """
    Create a run directory named after the structure.
    Example: output/runs/luxury-beachfront-resort-villa/
    If that folder already exists, appends _2, _3, etc.
    """
    global RUN_DIR, IMAGES_DIR, CLIPS_DIR, DEBUG_DIR

    slug = slugify(structure_name)
    run_name = slug

    # If folder already exists (re-running same structure), add suffix
    candidate = RUNS_DIR / run_name
    if candidate.exists():
        counter = 2
        while (RUNS_DIR / f"{slug}_{counter}").exists():
            counter += 1
        run_name = f"{slug}_{counter}"

    RUN_DIR = RUNS_DIR / run_name
    IMAGES_DIR = RUN_DIR / "images"
    CLIPS_DIR = RUN_DIR / "clips"
    DEBUG_DIR = RUN_DIR / "debug"

    for d in [RUN_DIR, IMAGES_DIR, CLIPS_DIR, DEBUG_DIR, LIBRARY_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    log(f"Run directory: {RUN_DIR}", "OK")
    return RUN_DIR


def ensure_base_dirs():
    """Create the base output structure (runs/, library/)."""
    for d in [BASE_OUTPUT_DIR, RUNS_DIR, LIBRARY_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def check_ffmpeg():
    """Verify FFmpeg is installed before starting."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return False
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def download_file(url, dest_path):
    """Download a file from URL to local path with retries."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, stream=True, timeout=300)
            resp.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            log(f"Downloaded -> {dest_path}", "OK")
            return dest_path
        except (requests.RequestException, IOError) as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF_BASE ** (attempt + 1)
                log(f"Download failed (attempt {attempt+1}/{MAX_RETRIES}): {e} — retrying in {wait}s", "ERR")
                time.sleep(wait)
            else:
                raise


# ---------------------------------------------
# STATE MANAGEMENT (Resume Support)
# ---------------------------------------------
def load_state(run_dir=None):
    """Load pipeline state from disk if it exists.

    If run_dir is specified, loads from that run.
    Otherwise, finds the most recent incomplete run.
    """
    if run_dir:
        state_path = Path(run_dir) / "state.json"
        if state_path.exists():
            with open(state_path) as f:
                return json.load(f)
        return None

    # Find most recent incomplete run
    if not RUNS_DIR.exists():
        return None
    runs = sorted(RUNS_DIR.iterdir(), reverse=True)
    for run in runs:
        state_path = run / "state.json"
        if state_path.exists():
            with open(state_path) as f:
                state = json.load(f)
            if state.get("phase") != "complete":
                state["_run_dir"] = str(run)
                return state
    return None


def save_state(state):
    """Persist pipeline state to disk after each successful step."""
    state_path = RUN_DIR / "state.json"
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2)


def clear_state():
    """Remove state file for a fresh start (clears most recent incomplete run)."""
    if not RUNS_DIR.exists():
        return
    runs = sorted(RUNS_DIR.iterdir(), reverse=True)
    for run in runs:
        state_path = run / "state.json"
        if state_path.exists():
            with open(state_path) as f:
                state = json.load(f)
            if state.get("phase") != "complete":
                state_path.unlink(missing_ok=True)
                log(f"Cleared state for: {run.name}", "OK")
                return


# ---------------------------------------------
# CATALOG TRACKING
# ---------------------------------------------
def load_catalog():
    """Load the catalog of all runs."""
    if CATALOG_PATH.exists():
        with open(CATALOG_PATH) as f:
            return json.load(f)
    return {"runs": []}


def save_catalog(catalog):
    """Save the catalog to disk."""
    with open(CATALOG_PATH, "w") as f:
        json.dump(catalog, f, indent=2)


def catalog_add_run(structure_name, run_dir, library_path=None, duration=None,
                    status="complete", cost=None, error=None):
    """Add a completed (or failed) run to the catalog."""
    ensure_base_dirs()
    catalog = load_catalog()

    entry = {
        "structure": structure_name,
        "date": datetime.now().isoformat(),
        "run_dir": str(run_dir),
        "status": status,
    }
    if library_path:
        entry["library_file"] = str(library_path)
    if duration is not None:
        entry["video_duration_sec"] = round(duration, 1)
    if cost is not None:
        entry["estimated_cost"] = round(cost, 2)
    if error:
        entry["error"] = str(error)

    catalog["runs"].append(entry)
    save_catalog(catalog)
    log(f"Catalog updated — {len(catalog['runs'])} total runs", "OK")
    return entry


# ---------------------------------------------
# STEP 0: INTERACTIVE STRUCTURE SELECTION
# ---------------------------------------------
def _fetch_structure_options(already_seen=None):
    """Call Claude to get 10 structure options. Returns list of strings."""
    base_prompt = """Generate a numbered list of exactly 10 diverse, visually dramatic architectural structures suitable for an exterior drone-view construction time-lapse video.

Each should be a full exterior structure viewed from outside. Include a mix of:
- Residential (mansions, villas, estates)
- Commercial (towers, complexes, hotels)
- Unique/dramatic (treehouses, cliff houses, floating structures)

Respond with ONLY a JSON array of 10 strings, no markdown, no explanation:
["structure 1", "structure 2", ..., "structure 10"]"""

    if already_seen:
        avoid_list = ", ".join(f'"{s}"' for s in already_seen)
        base_prompt += f"\n\nIMPORTANT: Do NOT repeat any of these previously suggested structures: [{avoid_list}]. Generate completely different ideas."

    for attempt in range(MAX_RETRIES):
        try:
            log(f"Calling Claude API (attempt {attempt+1}/{MAX_RETRIES})...", "WAIT")
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-sonnet-4-5-20250929",
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": base_prompt}],
                },
                timeout=60,
            )
            if resp.status_code == 401:
                log("Invalid Anthropic API key — check ANTHROPIC_API_KEY", "ERR")
                sys.exit(1)
            resp.raise_for_status()
            break
        except requests.exceptions.ReadTimeout:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF_BASE ** (attempt + 1)
                log(f"Claude API timed out — retrying in {wait}s", "ERR")
                time.sleep(wait)
            else:
                raise RuntimeError("Claude API timed out after all retries")

    raw_text = resp.json()["content"][0]["text"].strip()

    # Parse JSON (strip markdown fences if present)
    clean = raw_text
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1]
        clean = clean.rsplit("```", 1)[0]

    return json.loads(clean)


def select_structure_interactive():
    """
    Ask Claude for 10 structure options, display them, and let the user pick.
    Type 'r' or '0' to regenerate a fresh batch of 10 different ideas.
    Returns the chosen structure description string.
    """
    already_seen = []
    round_num = 1

    while True:
        log(f"Fetching structure options from Claude (round {round_num})...", "STEP")
        structures = _fetch_structure_options(already_seen if already_seen else None)
        already_seen.extend(structures)

        # Display options
        print(f"\n  {'='*50}")
        print(f"  SELECT A STRUCTURE (round {round_num})")
        print(f"  {'='*50}")
        for i, s in enumerate(structures, 1):
            print(f"  {i:2d}. {s}")
        print(f"  {'='*50}")
        print(f"   r. Generate 10 new ideas")

        # Get user choice
        while True:
            try:
                choice = input("\n  Enter a number (1-10) or 'r' to regenerate: ").strip().lower()
                if choice in ("r", "0"):
                    round_num += 1
                    log("Regenerating — fetching 10 completely different ideas...", "STEP")
                    break  # break inner loop to regenerate
                idx = int(choice)
                if 1 <= idx <= len(structures):
                    selected = structures[idx - 1]
                    log(f"Selected: {selected}", "OK")
                    return selected
                else:
                    print(f"  Please enter a number between 1 and {len(structures)}")
            except ValueError:
                print("  Please enter a valid number or 'r' to regenerate")
            except (EOFError, KeyboardInterrupt):
                print("\n  Cancelled.")
                sys.exit(0)


# ---------------------------------------------
# STEP 1: PROMPT GENERATION (Anthropic Claude)
# ---------------------------------------------
def generate_prompts(structure_input=None, choice_number=None):
    """
    Call Claude to generate all image + video prompts as structured JSON.

    Args:
        structure_input: Free-text description (e.g. "modern japanese zen garden")
        choice_number:   If None, Claude picks from a list. If int, used as selection.
    """
    phase_banner(1, 4, "PROMPT GENERATION")
    log("Generating prompts via Claude API...", "STEP")

    if structure_input:
        user_message = f"Generate the full cinematic workflow for this structure: {structure_input}"
    elif choice_number:
        user_message = f"Generate the full cinematic workflow for option number {choice_number} from a list of 10 diverse architectural environments. Pick something visually dramatic."
    else:
        user_message = "Pick the most visually dramatic architectural environment and generate the full cinematic workflow for it."

    for attempt in range(MAX_RETRIES):
        try:
            log(f"Calling Claude API (attempt {attempt+1}/{MAX_RETRIES})...", "WAIT")
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-sonnet-4-5-20250929",
                    "max_tokens": 8192,
                    "system": MASTER_PROMPT,
                    "messages": [{"role": "user", "content": user_message}],
                },
                timeout=120,
            )

            if resp.status_code == 401:
                log("Invalid Anthropic API key — check ANTHROPIC_API_KEY", "ERR")
                sys.exit(1)
            resp.raise_for_status()
            break
        except requests.exceptions.ReadTimeout:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF_BASE ** (attempt + 1)
                log(f"Claude API timed out — retrying in {wait}s", "ERR")
                time.sleep(wait)
            else:
                raise RuntimeError("Claude API timed out after all retries")

    raw_text = resp.json()["content"][0]["text"]

    # Save raw response for debugging
    if DEBUG_DIR:
        with open(DEBUG_DIR / "claude_raw_response.txt", "w") as f:
            f.write(raw_text)

    # Parse JSON (strip markdown fences if present)
    clean = raw_text.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1]  # remove first line
        clean = clean.rsplit("```", 1)[0]  # remove last fence

    prompts = json.loads(clean)

    log(f"Structure: {prompts['structure_name']}", "OK")
    log(f"Generated {len(prompts['image_prompts'])} image prompts", "OK")
    log(f"Generated {len(prompts['video_prompts'])} video prompts", "OK")

    # Save prompts for reference (in run dir if available, else base)
    prompts_path = RUN_DIR / "prompts.json" if RUN_DIR else BASE_OUTPUT_DIR / "prompts.json"
    with open(prompts_path, "w") as f:
        json.dump(prompts, f, indent=2)

    return prompts


# ---------------------------------------------
# STEP 2: IMAGE GENERATION (WaveSpeed / Nano Banana)
# ---------------------------------------------
def wavespeed_submit(model, payload):
    """Submit a task to WaveSpeed API with retries. Returns the request ID."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                f"{WAVESPEED_BASE_URL}/{model}",
                headers={
                    "Authorization": f"Bearer {WAVESPEED_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=30,
            )

            # Handle specific error codes
            if resp.status_code == 401:
                log("Invalid WaveSpeed API key — check WAVESPEED_API_KEY", "ERR")
                sys.exit(1)
            if resp.status_code == 402:
                log("WaveSpeed account has insufficient funds — top up at wavespeed.ai", "ERR")
                sys.exit(1)
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", RETRY_BACKOFF_BASE ** (attempt + 1)))
                log(f"Rate limited — waiting {retry_after}s before retry", "WAIT")
                time.sleep(retry_after)
                continue

            resp.raise_for_status()
            data = resp.json()

            # Save raw response for debugging
            if DEBUG_DIR:
                with open(DEBUG_DIR / f"submit_{model.replace('/', '_')}_{int(time.time())}.json", "w") as f:
                    json.dump(data, f, indent=2)

            request_id = data.get("data", {}).get("id") or data.get("id")
            if not request_id:
                raise ValueError(f"No request ID in response: {data}")
            return request_id

        except requests.exceptions.ConnectionError as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF_BASE ** (attempt + 1)
                log(f"Connection error (attempt {attempt+1}/{MAX_RETRIES}): {e} — retrying in {wait}s", "ERR")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(f"Failed to submit task after {MAX_RETRIES} attempts")


def wavespeed_poll(request_id, max_wait=600, interval=5):
    """Poll WaveSpeed for task completion. Returns the output URLs."""
    url = f"{WAVESPEED_BASE_URL}/predictions/{request_id}/result"
    headers = {"Authorization": f"Bearer {WAVESPEED_API_KEY}"}

    start = time.time()
    consecutive_errors = 0

    while time.time() - start < max_wait:
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            consecutive_errors = 0  # Reset on success
        except requests.RequestException as e:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                raise RuntimeError(f"Polling failed {consecutive_errors} times in a row: {e}")
            log(f"Poll error (will retry): {e}", "ERR")
            time.sleep(interval)
            continue

        status = data.get("data", {}).get("status") or data.get("status", "")

        if status in ("completed", "succeeded"):
            outputs = data.get("data", {}).get("outputs") or data.get("outputs")
            # Handle different response formats
            if isinstance(outputs, list):
                return outputs
            elif isinstance(outputs, dict):
                return [outputs.get("url") or outputs.get("video_url")]
            # Try alternate paths
            output = data.get("data", {}).get("output")
            if output:
                return [output] if isinstance(output, str) else output
            return outputs

        elif status in ("failed", "error"):
            error_msg = data.get("data", {}).get("error") or data.get("error", "Unknown")
            raise RuntimeError(f"WaveSpeed task failed: {error_msg}")

        elapsed = int(time.time() - start)
        log(f"Status: {status} ({elapsed}s elapsed)", "WAIT")
        time.sleep(interval)

    raise TimeoutError(f"WaveSpeed task {request_id} timed out after {max_wait}s")


def generate_images(prompts, state=None):
    """
    Generate all 6 images sequentially.
    Image 1: text-to-image (raw land)
    Images 2-6: edit (reference previous image + new prompt)

    If state is provided, skips already-completed images.

    Returns list of (local_path, remote_url) tuples.
    """
    phase_banner(2, 4, "IMAGE GENERATION")
    log("Starting image generation...", "STEP")

    # Recover already-completed images from state
    image_results = []
    start_from = 0
    if state and state.get("images"):
        for img in state["images"]:
            image_results.append((Path(img["local_path"]), img["url"]))
        start_from = len(image_results)
        if start_from > 0:
            log(f"Resuming — {start_from} images already complete, starting from image {start_from+1}", "OK")

    for i, img_prompt in enumerate(prompts["image_prompts"]):
        if i < start_from:
            continue

        prompt_text = img_prompt["prompt"]
        stage = img_prompt["stage"]
        step_start = time.time()
        num_images = len(prompts["image_prompts"])
        log(f"Generating Image {i+1}/{num_images} ({stage})...", "WAIT")

        if i == 0:
            # First image: pure text-to-image
            request_id = wavespeed_submit(IMAGE_MODEL, {
                "prompt": prompt_text,
                "resolution": "1k",
                "aspect_ratio": VIDEO_ASPECT_RATIO,
                "output_format": "png",
                "enable_sync_mode": False,
                "enable_base64_output": False,
            })
        else:
            # Subsequent images: edit endpoint with previous image as reference
            prev_url = image_results[i - 1][1]
            request_id = wavespeed_submit(IMAGE_EDIT_MODEL, {
                "prompt": prompt_text,
                "images": [prev_url],  # Array of reference image URLs
                "output_format": "png",
                "enable_sync_mode": False,
                "enable_base64_output": False,
            })

        # Poll for completion
        outputs = wavespeed_poll(request_id, max_wait=120, interval=3)
        image_url = outputs[0] if isinstance(outputs[0], str) else outputs[0].get("url")

        # Download locally (clean filename: 1_raw_land.png, 2_land_clearing.png, etc.)
        local_path = IMAGES_DIR / f"{i+1}_{stage}.png"
        download_file(image_url, local_path)
        image_results.append((local_path, image_url))

        elapsed = time.time() - step_start
        log(f"Image {i+1} complete ({elapsed:.0f}s)", "OK")

        # Save state after each image so we can resume
        if state is not None:
            state["images"] = [
                {"local_path": str(p), "url": u} for p, u in image_results
            ]
            save_state(state)

    return image_results


# ---------------------------------------------
# STEP 3: VIDEO GENERATION (WaveSpeed / Veo 3.1)
# ---------------------------------------------
def generate_videos(prompts, image_results, state=None):
    """
    Generate 5 videos using first-frame + last-frame interpolation.
    Video 1: Image 1 -> Image 2 (raw land -> land clearing)
    Video 2: Image 2 -> Image 3 (land clearing -> foundation)
    Video 3: Image 3 -> Image 4 (foundation -> mid construction)
    Video 4: Image 4 -> Image 5 (mid construction -> completed)
    Video 5: Image 5 -> Image 6 (completed -> activated)

    If state is provided, skips already-completed videos.

    Returns list of local video file paths.
    """
    phase_banner(3, 4, "VIDEO GENERATION")
    log("Starting video generation...", "STEP")

    # Recover already-completed videos from state
    video_paths = []
    start_from = 0
    if state and state.get("videos"):
        for vid in state["videos"]:
            video_paths.append(Path(vid))
        start_from = len(video_paths)
        if start_from > 0:
            log(f"Resuming — {start_from} videos already complete, starting from video {start_from+1}", "OK")

    for i, vid_prompt in enumerate(prompts["video_prompts"]):
        if i < start_from:
            continue

        first_idx = vid_prompt["first_image"] - 1  # 0-indexed
        last_idx = vid_prompt["last_image"] - 1
        prompt_text = vid_prompt["prompt"]

        first_url = image_results[first_idx][1]
        last_url = image_results[last_idx][1]

        step_start = time.time()
        num_videos = len(prompts["video_prompts"])
        log(f"Generating Video {i+1}/{num_videos} (Image {first_idx+1} -> Image {last_idx+1})...", "WAIT")

        request_id = wavespeed_submit(VIDEO_MODEL, {
            "prompt": prompt_text,
            "image": first_url,
            "last_image": last_url,
            "duration": VIDEO_DURATION,
            "resolution": VIDEO_RESOLUTION,
            "aspect_ratio": VIDEO_ASPECT_RATIO,
            "generate_audio": GENERATE_AUDIO,
        })

        # Video generation takes longer — poll with more patience
        outputs = wavespeed_poll(request_id, max_wait=600, interval=10)
        video_url = outputs[0] if isinstance(outputs[0], str) else outputs[0].get("url")

        # Descriptive filename: 1_raw_land_to_land_clearing.mp4
        stage_from = prompts["image_prompts"][first_idx]["stage"]
        stage_to = prompts["image_prompts"][last_idx]["stage"]
        local_path = CLIPS_DIR / f"{i+1}_{stage_from}_to_{stage_to}.mp4"
        download_file(video_url, local_path)
        video_paths.append(local_path)

        elapsed = time.time() - step_start
        log(f"Video {i+1} complete ({elapsed:.0f}s)", "OK")

        # Save state after each video so we can resume
        if state is not None:
            state["videos"] = [str(p) for p in video_paths]
            save_state(state)

    return video_paths


# ---------------------------------------------
# STEP 4: ASSEMBLY (FFmpeg)
# ---------------------------------------------
def assemble_final_video(video_paths, music_path=None, structure_name=None):
    """
    Concatenate video clips and optionally mix in background music.

    Uses FFmpeg:
      1. Concat all clips in sequence
      2. If music provided: mix at -20dB with fade-out
      3. Export final video to run dir + copy to library

    Returns (run_path, library_path) tuple.
    """
    phase_banner(4, 4, "VIDEO ASSEMBLY")
    log("Assembling final video...", "STEP")

    # Create concat file list for FFmpeg
    concat_file = RUN_DIR / "concat_list.txt"
    with open(concat_file, "w") as f:
        for vp in video_paths:
            f.write(f"file '{Path(vp).resolve()}'\n")

    # Step 1: Concatenate clips
    concat_output = RUN_DIR / "concat_raw.mp4"
    result = subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_file),
        "-c", "copy",
        str(concat_output),
    ], capture_output=True, text=True)
    if result.returncode != 0:
        log(f"FFmpeg concat failed: {result.stderr}", "ERR")
        raise RuntimeError(f"FFmpeg concat failed: {result.stderr}")
    log("Clips concatenated", "OK")

    # Step 2: Get total duration for fade calculation
    probe = subprocess.run([
        "ffprobe", "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(concat_output),
    ], capture_output=True, text=True)
    total_duration = float(probe.stdout.strip())
    log(f"Total duration: {total_duration:.1f}s", "INFO")

    # Final video goes directly in the run directory
    final_output = RUN_DIR / "final.mp4"

    if music_path and Path(music_path).exists():
        # Mix in background music at -20dB with 5s fade-out at end
        fade_start = max(0, total_duration - 5)
        result = subprocess.run([
            "ffmpeg", "-y",
            "-i", str(concat_output),
            "-i", str(music_path),
            "-filter_complex",
            f"[1:a]volume=-20dB,afade=t=out:st={fade_start}:d=5[bg];"
            f"[0:a][bg]amix=inputs=2:duration=shortest[aout]",
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            str(final_output),
        ], capture_output=True, text=True)
        if result.returncode != 0:
            log(f"FFmpeg music mix failed: {result.stderr}", "ERR")
            raise RuntimeError(f"FFmpeg music mix failed: {result.stderr}")
        log("Music mixed in", "OK")
    else:
        # No music -- check if video has audio already
        has_audio = subprocess.run([
            "ffprobe", "-v", "quiet",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(concat_output),
        ], capture_output=True, text=True)

        if has_audio.stdout.strip():
            # Has audio from Veo 3.1, just copy
            result = subprocess.run([
                "ffmpeg", "-y",
                "-i", str(concat_output),
                "-c", "copy",
                str(final_output),
            ], capture_output=True, text=True)
        else:
            # No audio at all -- add silent track for compatibility
            result = subprocess.run([
                "ffmpeg", "-y",
                "-i", str(concat_output),
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-c:v", "copy",
                "-c:a", "aac",
                "-shortest",
                str(final_output),
            ], capture_output=True, text=True)

        if result.returncode != 0:
            log(f"FFmpeg final output failed: {result.stderr}", "ERR")
            raise RuntimeError(f"FFmpeg final output failed: {result.stderr}")

        log("No music file provided -- used video audio only", "INFO")

    # Copy final video to library/ — named after the structure
    slug = slugify(structure_name) if structure_name else "video"
    library_name = f"{slug}.mp4"
    library_path = LIBRARY_DIR / library_name

    # If same name exists (re-run), add suffix
    if library_path.exists():
        counter = 2
        while (LIBRARY_DIR / f"{slug}_{counter}.mp4").exists():
            counter += 1
        library_path = LIBRARY_DIR / f"{slug}_{counter}.mp4"

    shutil.copy2(str(final_output), str(library_path))
    log(f"Library copy -> {library_path}", "OK")

    # Cleanup temp files
    concat_output.unlink(missing_ok=True)
    concat_file.unlink(missing_ok=True)

    log(f"Final video -> {final_output}", "OK")
    return final_output, library_path, total_duration


# ---------------------------------------------
# STEP 5 (OPTIONAL): UPSCALE
# ---------------------------------------------
def upscale_video(video_path):
    """
    Upscale video using WaveSpeed's Real-ESRGAN or similar.
    Only needed if you generated at 720p.
    """
    if VIDEO_RESOLUTION == "1080p":
        log("Already at 1080p -- skipping upscale", "INFO")
        return video_path

    log("Upscaling video...", "STEP")
    # WaveSpeed has FlashVSR and other upscalers
    # For now, we generate at 1080p natively so this is optional
    # You could add: wavespeed.run("wavespeed-ai/flashvsr", {"video": url})
    return video_path


# ---------------------------------------------
# COST ESTIMATOR
# ---------------------------------------------
def estimate_cost(quiet=False):
    """Estimate the cost per video based on current WaveSpeed pricing."""
    image_cost = 6 * 0.14          # 6 images x ~$0.14 each (Nano Banana Pro)
    video_cost = 5 * 0.80          # 5 videos x $0.80 each (Veo 3.1 Fast, no audio)
    claude_cost = 0.05             # ~1 Claude API call
    total = image_cost + video_cost + claude_cost

    if not quiet:
        print("\n  Cost Estimate Per Video:")
        print(f"     Images (6x Nano Banana Pro):  ${image_cost:.2f}")
        print(f"     Videos (5x Veo 3.1 Fast):     ${video_cost:.2f}")
        print(f"     Prompts (1x Claude Sonnet):    ${claude_cost:.2f}")
        print(f"     ---------------------------------")
        print(f"     Total:                         ${total:.2f}")
        print()
    return total


# ---------------------------------------------
# BATCH MODE
# ---------------------------------------------
def run_batch(structures, music_path=None):
    """
    Generate multiple videos in sequence.
    Each video gets its own run directory.

    Args:
        structures: List of structure descriptions
        music_path: Optional path to background music file
    """
    log(f"BATCH MODE: Generating {len(structures)} videos", "STEP")
    ensure_base_dirs()

    results = []
    for i, structure in enumerate(structures):
        print(f"\n  {'='*50}")
        log(f"Batch {i+1}/{len(structures)}: {structure}", "STEP")
        print(f"  {'='*50}")

        try:
            # Each batch item gets its own run directory
            prompts = generate_prompts(structure_input=structure)
            create_run_dir(prompts["structure_name"])

            state = {"phase": "images", "images": [], "videos": [], "structure": structure}
            save_state(state)

            image_results = generate_images(prompts, state=state)
            state["phase"] = "videos"
            save_state(state)

            video_paths = generate_videos(prompts, image_results, state=state)
            state["phase"] = "assembly"
            save_state(state)

            final, library_path, duration = assemble_final_video(
                video_paths, music_path, structure_name=prompts["structure_name"]
            )

            state["phase"] = "complete"
            save_state(state)

            catalog_add_run(
                prompts["structure_name"], RUN_DIR,
                library_path=library_path, duration=duration,
                cost=estimate_cost(quiet=True),
            )

            results.append({"structure": structure, "output": str(final), "library": str(library_path), "status": "success"})
        except Exception as e:
            log(f"Batch item {i+1} failed: {e}", "ERR")
            catalog_add_run(structure, RUN_DIR or "unknown", status="failed", error=e)
            results.append({"structure": structure, "error": str(e), "status": "failed"})

    # Summary
    print(f"\n  {'='*50}")
    print("  BATCH RESULTS")
    print(f"  {'='*50}")
    for r in results:
        status = "OK" if r["status"] == "success" else "FAIL"
        print(f"  [{status}] {r['structure']}: {r.get('output', r.get('error'))}")

    return results


# ---------------------------------------------
# MAIN
# ---------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="AI Construction Time-Lapse Video Pipeline")
    parser.add_argument("--structure", type=str, help="Structure description (e.g. 'luxury beachfront resort villa')")
    parser.add_argument("--choice", type=int, help="Pick from auto-generated list (1-10)")
    parser.add_argument("--music", type=str, help="Path to background music file (.mp3)")
    parser.add_argument("--estimate", action="store_true", help="Show cost estimate and exit")
    parser.add_argument("--batch", type=str, help="Path to JSON file with list of structures for batch mode")
    parser.add_argument("--landscape", action="store_true", help="Generate in 16:9 landscape format (default is 9:16 vertical)")
    parser.add_argument("--resume", action="store_true", help="Resume from last saved state")
    parser.add_argument("--fresh", action="store_true", help="Clear saved state and start fresh")
    parser.add_argument("--dry-run", action="store_true", help="Generate prompts only (no images/video)")
    parser.add_argument("--catalog", action="store_true", help="Show catalog of all runs and exit")
    args = parser.parse_args()

    # Cost estimate doesn't need API keys
    if args.estimate:
        estimate_cost()
        return

    # Show catalog
    if args.catalog:
        ensure_base_dirs()
        catalog = load_catalog()
        if not catalog["runs"]:
            print("  No runs yet.")
            return
        print(f"\n  {'='*60}")
        print(f"  PIPELINE CATALOG — {len(catalog['runs'])} runs")
        print(f"  {'='*60}")
        for i, run in enumerate(catalog["runs"], 1):
            status = "OK" if run["status"] == "complete" else "FAIL"
            date = run["date"][:10]
            dur = run.get("video_duration_sec", "?")
            cost = run.get("estimated_cost", "?")
            print(f"  {i:3d}. [{status}] {date}  {run['structure']}")
            print(f"       Duration: {dur}s | Cost: ${cost} | {run.get('library_file', run['run_dir'])}")
        print(f"  {'='*60}\n")
        return

    # Validate API keys
    if not ANTHROPIC_API_KEY:
        print("  [!] Set ANTHROPIC_API_KEY environment variable")
        sys.exit(1)
    if not WAVESPEED_API_KEY and not args.dry_run:
        print("  [!] Set WAVESPEED_API_KEY environment variable")
        sys.exit(1)

    # Check FFmpeg (not needed for dry-run)
    if not args.dry_run and not check_ffmpeg():
        print("  [!] FFmpeg not found. Install with: brew install ffmpeg")
        sys.exit(1)

    # Landscape mode override
    global VIDEO_ASPECT_RATIO
    if args.landscape:
        VIDEO_ASPECT_RATIO = "16:9"
        log("Landscape mode: 16:9 aspect ratio", "INFO")

    # Batch mode
    if args.batch:
        with open(args.batch) as f:
            structures = json.load(f)
        run_batch(structures, music_path=args.music)
        return

    # -- Single video pipeline --
    print(f"\n  {'='*50}")
    print("  CONSTRUCTION TIME-LAPSE PIPELINE")
    print(f"  {'='*50}")

    ensure_base_dirs()
    estimate_cost()

    # Handle fresh start
    if args.fresh:
        clear_state()
        log("Cleared saved state — starting fresh", "INFO")

    start_time = time.time()

    # Check for resume state
    state = None
    if args.resume:
        state = load_state()
        if state:
            # Restore the run directory from saved state
            saved_run_dir = state.pop("_run_dir", None)
            if saved_run_dir:
                global RUN_DIR, IMAGES_DIR, CLIPS_DIR, DEBUG_DIR
                RUN_DIR = Path(saved_run_dir)
                IMAGES_DIR = RUN_DIR / "images"
                CLIPS_DIR = RUN_DIR / "clips"
                DEBUG_DIR = RUN_DIR / "debug"
                log(f"Resuming run: {RUN_DIR.name}", "OK")
            log(f"Resuming from phase: {state.get('phase', 'unknown')}", "OK")
        else:
            log("No saved state found — starting from scratch", "INFO")

    if state is None:
        state = {"phase": "prompts", "images": [], "videos": []}

    # Interactive selection if no structure specified
    structure = args.structure
    if not structure and not args.choice and not args.resume:
        structure = select_structure_interactive()

    # Phase 1: Prompts
    if state["phase"] in ("prompts",):
        prompts = generate_prompts(
            structure_input=structure,
            choice_number=args.choice,
        )

        # Create run directory now that we know the structure name
        create_run_dir(prompts["structure_name"])

        # Re-save prompts into the run directory
        with open(RUN_DIR / "prompts.json", "w") as f:
            json.dump(prompts, f, indent=2)

        state["phase"] = "images"
        state["structure"] = prompts["structure_name"]
        save_state(state)
    else:
        # Load prompts from the run's directory
        with open(RUN_DIR / "prompts.json") as f:
            prompts = json.load(f)
        log(f"Loaded saved prompts for: {prompts['structure_name']}", "OK")

    # Dry-run stops here
    if args.dry_run:
        log(f"Dry run complete — prompts saved to {RUN_DIR / 'prompts.json'}", "OK")
        print(f"\n  Structure: {prompts['structure_name']}")
        print(f"  Run directory: {RUN_DIR}")
        for ip in prompts["image_prompts"]:
            print(f"  Image {ip['id']} ({ip['stage']}): {ip['prompt'][:80]}...")
        for vp in prompts["video_prompts"]:
            print(f"  Video {vp['id']}: {vp['prompt'][:80]}...")
        return

    # Phase 2: Images
    if state["phase"] in ("images",):
        image_results = generate_images(prompts, state=state)
        state["phase"] = "videos"
        save_state(state)
    else:
        # Recover image results from state
        image_results = [
            (Path(img["local_path"]), img["url"]) for img in state["images"]
        ]
        log(f"Loaded {len(image_results)} saved images", "OK")

    # Phase 3: Videos
    if state["phase"] in ("videos",):
        video_paths = generate_videos(prompts, image_results, state=state)
        state["phase"] = "assembly"
        save_state(state)
    else:
        video_paths = [Path(v) for v in state["videos"]]
        log(f"Loaded {len(video_paths)} saved videos", "OK")

    # Phase 4: Assembly
    final_video, library_path, duration = assemble_final_video(
        video_paths, music_path=args.music, structure_name=prompts["structure_name"]
    )

    # Phase 5: Upscale (optional)
    final_video = upscale_video(final_video)

    # Mark complete
    state["phase"] = "complete"
    save_state(state)

    # Add to catalog
    catalog_add_run(
        prompts["structure_name"], RUN_DIR,
        library_path=library_path, duration=duration,
        cost=estimate_cost(quiet=True),
    )

    elapsed = time.time() - start_time

    print(f"\n  {'='*50}")
    print(f"  PIPELINE COMPLETE")
    print(f"  {'='*50}")
    print(f"  Structure: {prompts['structure_name']}")
    print(f"  Run dir:   {RUN_DIR}")
    print(f"  Final:     {final_video}")
    print(f"  Library:   {library_path}")
    print(f"  Duration:  {duration:.1f}s")
    print(f"  Time:      {elapsed/60:.1f} minutes")
    print(f"  {'='*50}\n")


if __name__ == "__main__":
    main()
