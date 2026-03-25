"""Custom exception hierarchy for FaceVoice."""


class FaceVoiceError(Exception):
    """Base exception for all FaceVoice errors."""


class DetectionError(FaceVoiceError):
    """Face detection failed due to model/system error (not 'no faces found')."""


class EncodingError(FaceVoiceError):
    """Face encoding failed due to model/system error (not 'no landmarks')."""


class MatchingError(FaceVoiceError):
    """Face matching system error."""


class VoiceConnectionError(FaceVoiceError):
    """Voice pipeline connection failure."""


class ToolExecutionError(FaceVoiceError):
    """Tool execution failed."""


class DatabaseError(FaceVoiceError):
    """Database operation failed."""


class VisionError(FaceVoiceError):
    """Vision analysis or object detection failed."""
