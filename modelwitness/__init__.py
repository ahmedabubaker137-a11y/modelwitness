"""ModelWitness: condition-specific evidence for model explanations."""

from .auditor import ModelAuditor
from .endpoints import HTTPSPredictor
from .engine import EREConfig, ExplanationReliabilityEngine
from .policies import AuditRiskPolicy
from .sampling import IndependentModelSampler, ModelProposal

__version__ = "0.2.0"
__all__ = [
           "AuditRiskPolicy",
           "EREConfig",
           "ExplanationReliabilityEngine",
           "HTTPSPredictor",
           "IndependentModelSampler",
           "ModelAuditor",
           "ModelProposal",
]
