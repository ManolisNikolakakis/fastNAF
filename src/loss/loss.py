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

def calc_fdk_regularization_loss(loss, neural_volume, fdk_recon, weight, n_samples=8192):
    """Calculate MSE regularization loss between neural volume and FDK reconstruction."""
    if n_samples is not None and n_samples > 0:
        total_voxels = neural_volume.numel()
        n_samples = min(n_samples, total_voxels)
        indices = torch.randperm(total_voxels, device=neural_volume.device)[:n_samples]
        neural_sample = neural_volume.flatten()[indices]
        fdk_sample = fdk_recon.flatten()[indices]
        fdk_reg_loss = torch.mean((neural_sample - fdk_sample) ** 2)
    else:
        fdk_reg_loss = torch.mean((neural_volume - fdk_recon) ** 2)

    loss["loss"] += fdk_reg_loss * weight
    loss["loss_fdk_reg"] = fdk_reg_loss * weight
    return loss
