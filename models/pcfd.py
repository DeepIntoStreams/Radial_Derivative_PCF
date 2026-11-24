"""The original path characteristic function with complex unitary developments."""

from ._development import DevelopmentFeatureModel
from ._projections import UnitaryGenerators


class PCFD(DevelopmentFeatureModel):
    """Learn full complex unitary generators; return one development feature block."""

    default_learning_rate = 0.05

    def __init__(self, input_size: int, matrix_size: int = 5, heads: int = 8):
        super().__init__(UnitaryGenerators(input_size, matrix_size, heads))
