"""LIA — evidence-aware interpretability audits for fuzzy rule-based models."""
__version__='0.1.0'
# Foundation API retained for callers who evaluate the scalar index directly.
from .leite import evaluate, rectangle_volume, ellipsoid_volume, ball_volume, gaussian_2sigma_volume, BalancedVolumeReport
from .schema import (Term,Consequent,Rule,Snapshot,ActivationEvidence,PerformanceComparison,FidelityEvidence,GranularEvidence,TimedSnapshot,MechanismEvidence,ExternalValidation,AuditInput)
from .engine import (InterpretabilityAuditor,audit,Policy,Limit,Registry,CriterionSpec,Measurement,Status,PROFILES)
from .report import AuditReport,ComparisonMatrix
from .adapters import capture_iefs,from_iefs_base,gaussian_volume_evidence

from .inventory import CountGroup, GranuleInventory, ParameterInventory, covariance_ellipsoid_volume, center_cross_full, native_inventory
from .criteria import affine_similarity
from .inventory import gaussian_inventory
from .relative import relative_jj, compare_jj, RelativeJJ, RelativeJJRow
from .compatibility import assess_compatibility, CompatibilityReport, Capability
from .kaike import capture_kaike, KaikeCapture
