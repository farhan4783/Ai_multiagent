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
from project_marl.orchestrator.api import create_app, app

__all__ = [
    "AutonomousProjectCoordinator",
    "OrchestratorConfig",
    "CoordinatorObsAdapter",
    "MARLStepDecision",
    "OnlineExperienceBuffer",
    "TelemetryCalibrator",
    "create_app",
    "app",
]
