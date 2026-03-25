"""Agentic subsystem for FaceVoice.

Provides intelligent agents that collaborate to understand the scene,
manage memory, and drive conversation.
"""

from core.agents.vision_agent import VisionAgent
from core.agents.goal_tracker import GoalTracker

__all__ = ["VisionAgent", "GoalTracker"]
