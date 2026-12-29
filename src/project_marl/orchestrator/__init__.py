"""
Orchestrator package exposing the AutonomousProjectCoordinator and FastAPI application factory.
"""

from project_marl.orchestrator.coordinator import (
    AutonomousProjectCoordinator,
    OrchestratorConfig,
)
from project_marl.orchestrator.marl_adapter import CoordinatorObsAdapter, MARLStepDecision
from project_marl.orchestrator.calibration import (
    OnlineExperienceBuffer,
    TelemetryCalibrator,
)
from project_marl.orchestrator.a2a import (
    A2ATaskManager,
    A2ATaskSubmission,
    A2ATaskRecord,
    build_agent_card,
)
from project_marl.orchestrator.api import create_app, app

__all__ = [
    "AutonomousProjectCoordinator",
    "OrchestratorConfig",
    "CoordinatorObsAdapter",
    "MARLStepDecision",
    "OnlineExperienceBuffer",
    "TelemetryCalibrator",
    "A2ATaskManager",
    "A2ATaskSubmission",
    "A2ATaskRecord",
    "build_agent_card",
    "create_app",
    "app",
]
