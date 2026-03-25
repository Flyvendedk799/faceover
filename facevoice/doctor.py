"""Runtime diagnostics entrypoint for FaceVoice.

Usage:
    python -m facevoice.doctor
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from core.runtime_profile import RuntimeProfile, collect_startup_diagnostics
from gui.desktop.camera import CameraThread


def main() -> None:
    profile = RuntimeProfile()
    cameras = CameraThread.enumerate_cameras(max_check=5)
    preferred = profile.get("preferred_camera_index")
    chosen = preferred if preferred in cameras else (cameras[0] if cameras else None)
    diagnostics = collect_startup_diagnostics(
        available_cameras=cameras,
        chosen_camera=chosen,
        repository_path=config.DB_PATH,
        has_api_key=bool(config.OPENAI_API_KEY and config.OPENAI_API_KEY != "your-api-key-here"),
    )
    diagnostics["runtime_profile"] = json.dumps(profile.data, sort_keys=True)
    for key, value in diagnostics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
