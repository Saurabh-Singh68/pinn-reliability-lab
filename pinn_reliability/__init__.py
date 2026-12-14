"""Small tools for evaluating spatial error scores from PINN predictions."""

from .estimators import solve_1d_poisson_defect
from .metrics import evaluate_scores, ranking_metrics, selective_risk

__all__ = ["evaluate_scores", "ranking_metrics", "selective_risk", "solve_1d_poisson_defect"]
__version__ = "0.1.0"
