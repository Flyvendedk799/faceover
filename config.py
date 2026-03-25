"""Central configuration for FaceVoice."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "faces.db"

# ── OpenAI ─────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
REALTIME_MODEL = "gpt-4o-realtime-preview-2025-06-03"
TEXT_MODEL = "gpt-4o-mini"

# ── Camera ─────────────────────────────────────────────────────────
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 60

# ── Face Detection ─────────────────────────────────────────────────
FACE_DETECT_INTERVAL = 5          # Run full detection every N frames
FACE_DETECT_THRESHOLD = 0.5      # Min confidence for face detection
FACE_MATCH_THRESHOLD = 0.42      # Min cosine similarity for a match
FACE_UNKNOWN_TIMEOUT_S = 5.0     # Seconds before AI asks about unknown face

# ── Face Tracker ──────────────────────────────────────────────────
TRACKER_MAX_LOST_FRAMES = 150    # Tracks not seen for this many frames are removed (~5s)
TRACKER_IOU_THRESHOLD = 0.3      # Minimum IOU to continue a track (lower = tolerates more movement)
MAX_EMBEDDINGS_PER_PERSON = 10   # Store multiple angles for accuracy

# ── Voice / Realtime API ──────────────────────────────────────────
AUDIO_SAMPLE_RATE = 24000        # Required by Realtime API
AUDIO_CHANNELS = 1
AUDIO_CHUNK_MS = 100             # Send audio in 100ms chunks (lower latency)
AUDIO_CHUNK_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_CHUNK_MS // 1000

# VAD settings (server-side)
VAD_THRESHOLD = 0.4
VAD_SILENCE_DURATION_MS = 500

# ── GUI ────────────────────────────────────────────────────────────
WINDOW_TITLE = "FaceVoice"
BOX_COLOR_KNOWN = (0, 255, 0)       # Green for recognized faces
BOX_COLOR_UNKNOWN = (0, 165, 255)   # Orange for unknown faces
BOX_THICKNESS = 2
LABEL_FONT_SCALE = 0.7
LABEL_COLOR = (255, 255, 255)       # White text

# ── Context Updates ────────────────────────────────────────────────
SCENE_UPDATE_INTERVAL_S = 1.0    # How often to update AI scene context

# ── Vision (YOLO local) ──────────────────────────────────────────
YOLO_MODEL = "yolov8n.pt"       # 6MB nano model, auto-downloads
YOLO_CONFIDENCE = 0.55           # Reliable threshold, min-area filter handles noise
OBJECT_DETECT_INTERVAL = 7      # Run YOLO every N frames (coprime with FACE_DETECT=5)
OBJECT_MIN_CONSECUTIVE = 3      # Require 3 consecutive detections before displaying
OBJECT_LABEL_VOTE_WINDOW = 10   # Rolling label vote window for stability
OBJECT_EXCLUDED_CLASSES = {0}   # YOLO class IDs to exclude (0=person)
MOTION_THRESHOLD = 25.0         # Frame diff threshold for motion
OBJECT_IDLE_SKIP_CYCLES = 3     # Skip YOLO briefly when scene is stable

# ── Vision (GPT-4o on-demand) ────────────────────────────────────
VISION_MODEL = "gpt-4o"
VISION_RATE_LIMIT_S = 5.0       # Min seconds between GPT-4o Vision calls
VISION_MAX_TOKENS = 300
TOOL_EXECUTION_TIMEOUT_S = 10.0
TOOL_DEBOUNCE_WINDOW_S = 2.5

# ── Memory ────────────────────────────────────────────────────────
EMBEDDING_MODEL = "text-embedding-3-small"
MEMORY_TOP_K = 10               # Memories to inject into context
FACT_EXTRACTION_INTERVAL = 15   # Extract facts every N conversation turns
EMBEDDING_TIMEOUT_S = 15.0      # Timeout for embedding API calls
EXTRACTION_TIMEOUT_S = 30.0     # Timeout for fact extraction API calls
MEMORY_RECALL_THRESHOLD = 0.25  # Min cosine similarity for memory recall
AUTO_LEARN_QUALITY_GATE = 0.55  # Min detection confidence for auto-learning

# ── API Framework ─────────────────────────────────────────────────
APIS_DIR = BASE_DIR / "apis"
API_DEFAULT_TIMEOUT_S = 10.0
SHUTDOWN_TIMEOUT_S = 5.0
RUNTIME_PROFILE_PATH = DATA_DIR / "runtime_profile.json"

# ── Voice Model ──────────────────────────────────────────────────
VOICE_MODEL = "ash"             # alloy, echo, fable, onyx, nova, shimmer, ash

# ── HUD (BGR format for OpenCV) ──────────────────────────────────
HUD_PRIMARY = (255, 212, 0)     # Cyan #00D4FF
HUD_SECONDARY = (255, 136, 0)   # Blue #0088FF
HUD_ACCENT = (136, 255, 0)      # Green #00FF88
HUD_WARNING = (0, 184, 255)     # Amber #FFB800
HUD_BG = (30, 20, 15)           # Dark background tint
HUD_TEXT = (255, 220, 180)      # Light cyan text


def validate_config() -> list[str]:
    """Validate configuration and return list of warnings/errors."""
    issues = []

    if not OPENAI_API_KEY or OPENAI_API_KEY == "your-api-key-here":
        issues.append("WARNING: OPENAI_API_KEY not set — voice features disabled")

    if CAMERA_FPS <= 0:
        issues.append("ERROR: CAMERA_FPS must be positive")

    if not (0.0 <= FACE_DETECT_THRESHOLD <= 1.0):
        issues.append("ERROR: FACE_DETECT_THRESHOLD must be between 0 and 1")

    if not (0.0 <= FACE_MATCH_THRESHOLD <= 1.0):
        issues.append("ERROR: FACE_MATCH_THRESHOLD must be between 0 and 1")

    if FACE_DETECT_INTERVAL < 1:
        issues.append("ERROR: FACE_DETECT_INTERVAL must be >= 1")

    # Ensure data directory exists
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    return issues
