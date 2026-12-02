"""Independent implementation of Leite et al. (2024), Eq. (1)-(13).
DOI: 10.1109/FUZZ-IEEE60900.2024.10611937.
The caller supplies model-specific parameter counts and common-space geometry.
"""
from dataclasses import dataclass
from math import exp, fsum, isfinite, lgamma, log, log1p, pi, prod
from numbers import Integral, Real

@dataclass(frozen=True)
class BalancedVolumeReport:
    index: float
    equilibrium: float
    complexity_factor: float
    mean_features: float
    mean_parameters: float
    partitions: int
    ambient_dimension: int
    scaled_volumes: tuple[float, ...]
    population_variance: float
    counting_convention: str
    volume_convention: str
    warnings: tuple[str, ...]


def _int(x, name):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(x)


def _nonnegative(xs, name):
    out = []
    for x in xs:
        if isinstance(x, bool) or not isinstance(x, Real):
            raise ValueError(f'{name} must be real numbers')
        x = float(x)
        if not isfinite(x) or x < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
        out.append(x)
    if not out:
        raise ValueError(f'{name} cannot be empty')
    return tuple(out)


def evaluate(volumes, feature_counts, parameter_counts, *, ambient_dimension,
             counting_convention, volume_convention):
    """Eq. 1-9, with max-scaling and population (not sample) variance.

    All volumes must refer to the same normalized ambient space and a documented
    geometric convention. No model-specific parameter counts are guessed.
    Geometry, predictive fidelity, semantic validity, and human comprehension
    are not certified by the scalar index.
    """
    n = _int(ambient_dimension, 'ambient_dimension')
    vs = _nonnegative(volumes, 'volumes')
    fs = tuple(_int(x, 'feature count') for x in feature_counts)
    ps = tuple(_int(x, 'parameter count') for x in parameter_counts)
    c = len(vs)
    if len(fs) != c or len(ps) != c or any(f > n for f in fs):
        raise ValueError('Each partition needs a feature count (1..n) and parameter count')
    if not isinstance(counting_convention, str) or not counting_convention.strip():
        raise ValueError('Document the counting convention')
    if not isinstance(volume_convention, str) or not volume_convention.strip():
        raise ValueError('Document the volume convention')
    nh, th = fsum(fs)/c, fsum(ps)/c
    # Eq. (6): epsilon=10**(-3*n). Compute max+epsilon in log space
    # so epsilon does not underflow in high dimension.
    m = max(vs)
    if m == 0.0:
        scaled = (0.0,)*c
    else:
        lm, le = log(m), -3*n*log(10.0)
        largest, smallest = max(lm,le), min(lm,le)
        ld = largest + log1p(exp(smallest-largest))
        scaled = tuple(exp(log(v)-ld) if v else 0.0 for v in vs)
    avg = fsum(scaled)/c
    var = fsum((v-avg)**2 for v in scaled)/c
    equilibrium = min(1.0, max(0.0, 1.0-4.0*var))  # roundoff guard
    complexity = (1/(c*th) + 1/(nh*th) + 1/(nh*c))/3
    warnings=[]
    if m == 0.0:
        warnings.append('All volumes are zero: E=1 by the formula; coverage is not established.')
    elif any(v == 0 for v in vs):
        warnings.append('Pointwise/zero-volume granules exist; inspect coverage independently.')
    if c == 1:
        warnings.append('One granule: E=1 by construction; balance is uninformative.')
    return BalancedVolumeReport(equilibrium*complexity,equilibrium,complexity,nh,th,c,n,
                                scaled,var,counting_convention,volume_convention,tuple(warnings))


def rectangle_volume(lower, upper):
    """Eq. 13. Full-dimensional box on normalized [0,1]^n axes."""
    lo, hi = _nonnegative(lower,'lower'), _nonnegative(upper,'upper')
    if len(lo)!=len(hi) or any(a>b or b>1 for a,b in zip(lo,hi)):
        raise ValueError('Expected matched normalized bounds 0 <= lower <= upper <= 1')
    widths = tuple(b-a for a,b in zip(lo,hi))
    v = prod(widths)
    if v == 0 and all(widths):
        raise FloatingPointError('Positive volume underflow; use a high-precision representation')
    return v


def ellipsoid_volume(semiaxes):
    """Eq. 12. Unclipped n-dimensional ellipsoid in normalized coordinates."""
    a = _nonnegative(semiaxes, 'semiaxes')
    if any(v==0 for v in a): return 0.0
    n = len(a)
    v = exp((n/2)*log(pi)-lgamma(n/2+1)+fsum(log(x) for x in a))
    if not isfinite(v) or v==0:
        raise FloatingPointError('Volume outside representable positive range')
    return v


def ball_volume(radius, n):
    """Eq. 10; n-dimensional ball."""
    return ellipsoid_volume([radius]*_int(n,'n'))


def gaussian_2sigma_volume(sigmas):
    """Section IV-B's finite +/-2 sigma convention for Gaussian tails.

    This is an ellipsoidal surrogate, not exact fuzzy volume or joint 95% coverage.
    Use one common normalized ambient dimension. No silent clipping to the cube.
    """
    s = _nonnegative(sigmas,'sigmas')
    if any(v<=0 for v in s): raise ValueError('Gaussian sigmas must be positive')
    return ellipsoid_volume([2*v for v in s])
