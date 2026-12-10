import torch


def calc_mse_loss(loss, x, y, weight=1.0):
    """Projection MSE, added to loss["loss"] with the given weight."""
    loss_mse = torch.mean((x - y) ** 2)
    loss["loss"] += loss_mse * weight
    loss["loss_mse"] = loss_mse * weight
    return loss


def calc_prior_regularization_loss(loss, neural_samples, prior_samples, weight, voxel_weight=None):
    """Voxel-wise MSE to the prior; voxel_weight (CW) scales each voxel's term."""
    err = (neural_samples - prior_samples) ** 2
    if voxel_weight is not None:
        err = err * voxel_weight
    prior_reg_loss = torch.mean(err)
    loss["loss"] += prior_reg_loss * weight
    loss["loss_prior_reg"] = prior_reg_loss * weight
    return loss
