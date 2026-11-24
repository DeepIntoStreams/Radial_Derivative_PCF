"""The original path characteristic function with real orthogonal developments."""

from ._development import DevelopmentFeatureModel
from ._projections import OrthogonalGenerators


class OPCFD(DevelopmentFeatureModel):
    """Learn full real skew-symmetric generators; return one development block."""

    default_learning_rate = 0.05

    def __init__(self, input_size: int, matrix_size: int = 5, heads: int = 8):
        super().__init__(OrthogonalGenerators(input_size, matrix_size, heads))
