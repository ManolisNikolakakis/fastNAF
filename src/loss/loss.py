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

def calc_prior_regularization_loss(loss, neural_volume, prior_recon, weight, anatomy_mask=None, n_samples=8192):
    """Calculate MSE regularization loss between neural volume and FDK reconstruction."""
    
    if n_samples is not None and n_samples > 0:
        total_voxels = neural_volume.numel()
        n_samples = min(n_samples, total_voxels)
        indices = torch.randperm(total_voxels, device=neural_volume.device)[:n_samples]
        neural_sample = neural_volume.flatten()[indices]
        prior_sample = prior_recon.flatten()[indices]

        anatomy_mask=None
        
        if anatomy_mask is not None:
            mask_sample = anatomy_mask.flatten()[indices]
            diff_squared = (neural_sample - prior_sample) ** 2 * mask_sample
            prior_reg_loss = diff_squared.sum() / (mask_sample.sum() + 1e-8)
        else:
            prior_reg_loss = torch.mean((neural_sample - prior_sample) ** 2)
    else:
        if anatomy_mask is not None:
            diff_squared = (neural_volume - prior_recon) ** 2 * anatomy_mask
            prior_reg_loss = diff_squared.sum() / (anatomy_mask.sum() + 1e-8)
        else:
            prior_reg_loss = torch.mean((neural_volume - prior_recon) ** 2)

    loss["loss"] += prior_reg_loss * weight
    loss["loss_prior_reg"] = prior_reg_loss * weight
    return loss
