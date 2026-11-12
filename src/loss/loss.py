import torch


def calc_mse_loss(loss, x, y, weight=1.0):
    """
    Calculate mse loss.
    """
    # Compute loss
    loss_mse = torch.mean((x-y)**2)
    loss["loss"] += loss_mse * weight
    loss["loss_mse"] = loss_mse * weight
    return loss


def calc_tv_loss(loss, x, k):
    """
    Calculate total variation loss.
    Args:
        x (n1, n2, n3, 1): 3d density field.
        k: relative weight
    """
    n1, n2, n3 = x.shape
    tv_1 = torch.abs(x[1:,1:,1:]-x[:-1,1:,1:]).sum()
    tv_2 = torch.abs(x[1:,1:,1:]-x[1:,:-1,1:]).sum()
    tv_3 = torch.abs(x[1:,1:,1:]-x[1:,1:,:-1]).sum()
    tv = (tv_1+tv_2+tv_3) / (n1*n2*n3)
    loss["loss"] += tv * k
    loss["loss_tv"] = tv * k
    return loss

def calc_prior_regularization_loss(loss, neural_samples, prior_samples, weight, voxel_weight=None):
    err = (neural_samples - prior_samples) ** 2
    if voxel_weight is not None:  # opt-in change-aware prior: per-voxel trust in the prior (1 = full, 0 = none)
        err = err * voxel_weight
    prior_reg_loss = torch.mean(err)
    loss["loss"] += prior_reg_loss * weight
    loss["loss_prior_reg"] = prior_reg_loss * weight
    return loss
