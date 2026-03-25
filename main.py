"""FaceVoice — AI-Powered Facial Recognition with Voice Control.

Entry point for the desktop application.

Usage:
    python main.py
"""

import logging
import sys
import os
import warnings

# Suppress known third-party deprecation warnings.
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

# Ensure the project root is on the path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import validate_config
from core.logging_config import setup_logging

logger = logging.getLogger(__name__)


def _preload_dll_libraries() -> None:
    """Pre-import DLL-heavy ML libraries on the main thread.

    Windows DLL initialisation routines can fail when first invoked from
    a non-main thread (especially inside a running Qt event loop).
    Importing these libraries here — before any QThread is created —
    ensures the DLLs are loaded safely.
    """
    libs = [
        ("onnxruntime", "onnxruntime"),
        ("torch", "torch"),
        ("insightface", "insightface.app"),
        ("ultralytics", "ultralytics"),
    ]
    for name, module in libs:
        try:
            __import__(module)
            logger.info("Pre-loaded %s", name)
        except Exception as exc:
            logger.warning("Could not pre-load %s: %s", name, exc)


def _run_benchmark() -> None:
    """Run a quick performance benchmark (200 frames, no GUI)."""
    import time
    import numpy as np
    _preload_dll_libraries()

    from core.face.pipeline import FacePipeline
    from core.vision.object_detector import ObjectDetector
    from core.vision.motion_detector import MotionDetector

    pipeline = FacePipeline()
    obj_det = ObjectDetector()
    motion = MotionDetector()

    # Warmup
    warmup = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    pipeline.process_frame(warmup)

    n_frames = 200
    face_times = []
    yolo_times = []
    motion_times = []

    for i in range(n_frames):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        t0 = time.perf_counter()
        pipeline.process_frame(frame)
        face_times.append(time.perf_counter() - t0)

        if i % 4 == 3:
            t0 = time.perf_counter()
            obj_det.detect(frame)
            yolo_times.append(time.perf_counter() - t0)

        if i % 5 != 1:
            t0 = time.perf_counter()
            motion.detect(frame)
            motion_times.append(time.perf_counter() - t0)

    def _stats(name, times):
        if not times:
            return
        avg = sum(times) / len(times) * 1000
        mx = max(times) * 1000
        mn = min(times) * 1000
        print(f"  {name:12s}  avg={avg:6.1f}ms  min={mn:5.1f}ms  max={mx:6.1f}ms  n={len(times)}")

    print(f"\n--- Benchmark: {n_frames} frames ---")
    _stats("Face", face_times)
    _stats("YOLO", yolo_times)
    _stats("Motion", motion_times)
    total_avg = sum(face_times) / len(face_times) * 1000
    print(f"  Estimated FPS (face pipeline only): {1000 / total_avg:.1f}")
    print()


if __name__ == "__main__":
    # Use structured logging (pass json_format=True for production).
    setup_logging(level=logging.INFO, json_format=False)

    if "--benchmark" in sys.argv:
        _run_benchmark()
        sys.exit(0)

    issues = validate_config()
    has_errors = False
    for issue in issues:
        if issue.startswith("ERROR:"):
            logger.error(issue)
            has_errors = True
        else:
            logger.warning(issue)

    if has_errors:
        logger.error("Configuration errors found — exiting")
        sys.exit(1)

    # Pre-load DLL-heavy libraries on the main thread BEFORE Qt starts.
    _preload_dll_libraries()

    from gui.desktop.app import main
    main()
