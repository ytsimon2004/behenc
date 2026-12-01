"""Trial-structured design matrices built from basis-function convolution."""
from ._design_matrix import TrialDesignMatrix, CovariateDict, conv_basis, dense_conv

__all__ = ['TrialDesignMatrix', 'CovariateDict', 'conv_basis', 'dense_conv']
