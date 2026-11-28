"""Two global task loss weights, computed in FP32."""
import torch
from torch import nn

class GlobalLogSigma(nn.Module):
    """Two unconstrained log-variance parameters, one per axis, initialized at zero.

    L = 0.5 * sum_k (exp(-s_k) * mean((pred_k - gold_k)^2) + s_k)
    """

    def __init__(self):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(2))

    def loss(self, prediction, target):
        mse = (prediction.float() - target.float()).square().mean(0)
        scale = self.log_vars.float()
        return 0.5 * (torch.exp(-scale) * mse + scale).sum()
