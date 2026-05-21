# This source code is provided for the purposes of scientific reproducibility
# under the following limited license from Element AI Inc. The code is an
# implementation of the N-BEATS model (Oreshkin et al., N-BEATS: Neural basis
# expansion analysis for interpretable time series forecasting,
# https://arxiv.org/abs/1905.10437). The copyright to the source code is
# licensed under the Creative Commons - Attribution-NonCommercial 4.0
# International license (CC BY-NC 4.0):
# https://creativecommons.org/licenses/by-nc/4.0/.  Any commercial use (whether
# for the benefit of third parties or internally in production) requires an
# explicit license. The subject-matter of the N-BEATS model and associated
# materials are the property of Element AI Inc. and may be subject to patent
# protection. No license to patents is granted hereunder (whether express or
# implied). Copyright © 2020 Element AI Inc. All rights reserved.

"""
Loss functions for PyTorch.
"""

import torch as t
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pdb


def divide_no_nan(a, b):
    """
    a/b where the resulted NaN or Inf are replaced by 0.
    """
    result = a / b
    result[result != result] = .0
    result[result == np.inf] = .0
    return result


class mape_loss(nn.Module):
    def __init__(self):
        super(mape_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MAPE loss as defined in: https://en.wikipedia.org/wiki/Mean_absolute_percentage_error

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        weights = divide_no_nan(mask, target)
        return t.mean(t.abs((forecast - target) * weights))


class smape_loss(nn.Module):
    def __init__(self):
        super(smape_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        sMAPE loss as defined in https://robjhyndman.com/hyndsight/smape/ (Makridakis 1993)

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        return 200 * t.mean(divide_no_nan(t.abs(forecast - target),
                                          t.abs(forecast.data) + t.abs(target.data)) * mask)


class mase_loss(nn.Module):
    def __init__(self):
        super(mase_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MASE loss as defined in "Scaled Errors" https://robjhyndman.com/papers/mase.pdf

        :param insample: Insample values. Shape: batch, time_i
        :param freq: Frequency value
        :param forecast: Forecast values. Shape: batch, time_o
        :param target: Target values. Shape: batch, time_o
        :param mask: 0/1 mask. Shape: batch, time_o
        :return: Loss value
        """
        masep = t.mean(t.abs(insample[:, freq:] - insample[:, :-freq]), dim=1)
        masked_masep_inv = divide_no_nan(mask, masep[:, None])
        return t.mean(t.abs(target - forecast) * masked_masep_inv)


def patch_entropy_loss(X: t.Tensor, M: t.Tensor, eps=1e-4) -> t.Tensor:
    B, N, L = M.shape
    valid_mask = (M > 0.5).float()
    valid_diff_mask = valid_mask[:, :, 1:] * valid_mask[:, :, :-1]
    weighted_X = M * X.unsqueeze(1)
    diff = weighted_X[:, :, 1:] - weighted_X[:, :, :-1] 
    diff_sq = diff ** 2
    sum_diff_sq = t.sum(diff_sq * valid_diff_mask, dim=-1) 
    valid_length = t.sum(valid_diff_mask, dim=-1) 
    patch_entropy = sum_diff_sq / (valid_length + eps) 
    patch_entropy_std = t.std(patch_entropy, dim=1)
    return patch_entropy_std.mean() 


def diffs_to_soft_labels(diffs, centers, temperature=0.1):
    diffs = diffs.unsqueeze(-1) 
    centers = centers.view(1, 1, 1, -1) 
    negative_squared_distances = -((diffs - centers) ** 2)
    soft_label_matrix = F.softmax(negative_squared_distances / temperature, dim=-1)
    return soft_label_matrix

def calculate_entropy(prob_tensor):
    log_probs = torch.log(prob_tensor + 1e-12)
    entropy = -torch.sum(prob_tensor * log_probs, dim=-1) 
    return entropy


def calculate_std(entropy, mask):
    masked_entropy = entropy * mask
    patch_count = mask.sum(dim=1)
    masked_entropy_mean = masked_entropy.sum(dim=1) / patch_count.clamp(min=1e-4) 
    squared_diffs = (masked_entropy - masked_entropy_mean.unsqueeze(1)) ** 2 
    entropy_std = (mask * squared_diffs).sum(dim=1) / patch_count.clamp(min=1e-4)
    return torch.sqrt(entropy_std)