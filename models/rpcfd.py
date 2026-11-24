"""The original restricted path characteristic function using tridiagonal generators."""

from ._development import DevelopmentFeatureModel
from ._projections import RestrictedOrthogonalGenerators


class RPCFD(DevelopmentFeatureModel):
    """Learn tridiagonal real skew-symmetric generators; return one development block."""

    default_learning_rate = 0.5

    def __init__(self, input_size: int, matrix_size: int = 5, heads: int = 8):
        super().__init__(RestrictedOrthogonalGenerators(input_size, matrix_size, heads))
