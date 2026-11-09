import torch
import torch.nn as nn
from src.utils.attn_init import get_attenuation_value

def render(rays, net, net_fine, n_samples, n_fine, perturb, netchunk, raw_noise_std,
          prior_recon=None, method='nearest', use_anatomy_sampling=False,
          coord_noise_std=0.0, anatomy=None, uniform_frac=0.3, use_rho_coordinate=False, sp_sigma=0.0):
    n_rays = rays.shape[0]
    rays_o, rays_d, near, far = rays[...,:3], rays[...,3:6], rays[...,6:7], rays[...,7:]

    if use_anatomy_sampling and anatomy is not None:
        z_vals = anatomy_sampling(rays_o, rays_d, near, far, n_samples, anatomy, uniform_frac, perturb)
    else:
        t_vals = torch.linspace(0., 1., steps=n_samples, device=near.device)
        z_vals = near * (1. - t_vals) + far * (t_vals)
        z_vals = z_vals.expand([n_rays, n_samples])

        if perturb:
            # get intervals between samples
            mids = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
            upper = torch.cat([mids, z_vals[..., -1:]], -1)
            lower = torch.cat([z_vals[..., :1], mids], -1)
            # stratified samples in those intervals
            t_rand = torch.rand(z_vals.shape, device=lower.device)
            z_vals = lower + (upper - lower) * t_rand

    pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]  # [n_rays, n_samples, 3]
    bound = net.bound - 1e-6
    pts = pts.clamp(-bound, bound)

    #pts_normalized = pts / bound  # Normalize to [-1, 1]
    #near_boundary_mask = (torch.abs(pts_normalized) > 0.95).any(dim=-1)  # [n_rays, n_samples]
    #boundary_ray_fraction = near_boundary_mask.float().mean(dim=-1)  # [n_rays]
    #is_boundary_ray = boundary_ray_fraction > 0.5  # Ray is "bad" if >50% samples are at boundary

    near_boundary = (torch.abs(pts) > bound * 0.95).any(dim=-1).any(dim=-1)

    raw = run_network(sp_jitter(pts, sp_sigma, bound), net, netchunk, method, prior_recon, coord_noise_std, use_rho_coordinate)
    acc, weights = raw2outputs(raw, z_vals, rays_d, raw_noise_std)

    # ZERO OUT BOUNDARY RAYS in accumulation
    acc = torch.where(near_boundary, torch.zeros_like(acc), acc)

    if net_fine is not None and n_fine > 0:
        acc_0 = acc
        weights_0 = weights
        pts_0 = pts

        z_vals_mid = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        z_samples = sample_pdf(z_vals_mid, weights[..., 1:-1], n_fine, det=(perturb == 0.))
        z_samples = z_samples.detach()

        z_vals, _ = torch.sort(torch.cat([z_vals, z_samples], -1), -1)
        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
        pts = pts.clamp(-bound, bound)
        raw = run_network(sp_jitter(pts, sp_sigma, bound), net_fine, netchunk, method, prior_recon, coord_noise_std, use_rho_coordinate)
        acc, _ = raw2outputs(raw, z_vals, rays_d, raw_noise_std)

    ret = {"acc": acc, "pts":pts}
    if net_fine is not None and n_fine > 0:
        ret["acc0"] = acc_0
        ret["weights0"] = weights_0
        ret["pts0"] = pts_0
    
    for k in ret:
        if torch.isnan(ret[k]).any() or torch.isinf(ret[k]).any():
            print(f"! [Numerical Error] {k} contains nan or inf.")

    return ret


def sp_jitter(pts, sigma, bound):
    """Stochastic preconditioning: query the field at x + N(0, sigma^2), reflecting points
    back into [-bound, bound] (clamping would pile samples on the boundary). sigma=0 is a no-op."""
    if sigma <= 0.0:
        return pts
    u = torch.remainder(pts + sigma * torch.randn_like(pts) + bound, 4 * bound)
    return torch.where(u < 2 * bound, u, 4 * bound - u) - bound


def run_network(inputs, fn, netchunk, method, prior_recon=None, coord_noise_std=0.0, use_rho_coordinate=False):
    uvt_flat = torch.reshape(inputs, [-1, inputs.shape[-1]])

    if coord_noise_std > 0.0:
        noise = torch.randn_like(uvt_flat) * coord_noise_std
        uvt_flat = uvt_flat + noise

    if prior_recon is not None and use_rho_coordinate:
        origin, half = fn.prior_box  # voxel-centre box in world units
        coords = (uvt_flat - origin) / (2 * half) + 0.5
        rho_values = get_attenuation_value(coords, prior_recon, method)
        out_flat = torch.cat([fn(uvt_flat[i:i + netchunk], rho_values[i:i + netchunk]) 
                             for i in range(0, uvt_flat.shape[0], netchunk)], 0)
    else:
        out_flat = torch.cat([fn(uvt_flat[i:i + netchunk]) 
                             for i in range(0, uvt_flat.shape[0], netchunk)], 0)

    return out_flat.reshape(list(inputs.shape[:-1]) + [out_flat.shape[-1]])


def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0.):
    """Transforms model"s predictions to semantically meaningful values.
    Args:
        raw: [num_rays, num_samples along ray, 4]. Prediction from model.
        z_vals: [num_rays, num_samples along ray]. Integration time.
        rays_d: [num_rays, 3]. Direction of each ray.
    Returns:
        rgb_map: [num_rays, 3]. Estimated RGB color of a ray.
        disp_map: [num_rays]. Disparity map. Inverse of depth map.
        acc_map: [num_rays]. Sum of weights along each ray.
        weights: [num_rays, num_samples]. Weights assigned to each sampled color.
        depth_map: [num_rays]. Estimated distance to object.
    """

    dists = z_vals[..., 1:] - z_vals[..., :-1]
    dists = torch.cat([dists, torch.Tensor([1e-10]).expand(dists[..., :1].shape).to(dists.device)], -1)
    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)

    noise = 0.
    if raw_noise_std > 0.:
        noise = torch.randn(raw[..., 0].shape) * raw_noise_std
        noise = noise.to(raw.device)

    acc = torch.sum((raw[..., 0] + noise) * dists, dim=-1)

    if raw.shape[-1] == 1:
        eps = torch.ones_like(raw[:, :1, -1]) * 1e-10
        weights = torch.cat([eps, torch.abs(raw[:, 1:, -1] - raw[:, :-1, -1])], dim=-1)
        weights = weights / torch.max(weights)
    elif raw.shape[-1] == 2: # with jac
        weights = raw[..., 1] / torch.max(raw[..., 1])
    else:
        raise NotImplementedError("Wrong raw shape")

    return acc, weights


def sample_pdf(bins, weights, N_samples, det=False):
    # Get pdf
    weights = weights + 1e-5  # prevent nans
    pdf = weights / torch.sum(weights, -1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)  # (batch, len(bins))

    # Take uniform samples
    if det:
        u = torch.linspace(0., 1., steps=N_samples)
        u = u.expand(list(cdf.shape[:-1]) + [N_samples])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [N_samples])

    # Invert CDF
    u = u.contiguous().to(cdf.device)
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], -1)  # (batch, N_samples, 2)

    # cdf_g = tf.gather(cdf, inds_g, axis=-1, batch_dims=len(inds_g.shape)-2)
    # bins_g = tf.gather(bins, inds_g, axis=-1, batch_dims=len(inds_g.shape)-2)
    matched_shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, inds_g)

    denom = (cdf_g[..., 1] - cdf_g[..., 0])
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])

    return samples


def anatomy_sampling(rays_o, rays_d, near, far, n_samples, anatomy, uniform_frac, perturb, n_coarse=64):
    """Training-only: stratified samples over [near, far] plus inverse-CDF samples from the
    prior field F, restricted to the span of each ray inside the body mask M."""
    field, origin, half = anatomy  # field: [1, 2(F, M), D, H, W]; origin/half: voxel-centre box in world units
    n_rays, device = rays_o.shape[0], rays_o.device
    n_uni = int(round(n_samples * uniform_frac))

    # Stratified samples over the full bounding box
    t = torch.rand(n_rays, n_uni, device=device) if perturb else torch.full((n_rays, n_uni), .5, device=device)
    z_uni = near + (far - near) * (torch.arange(n_uni, device=device) + t) / n_uni

    # Evaluate F and M at n_coarse bin centres (grid_sample wants (z, y, x) for a [D, H, W] volume indexed [x, y, z])
    edges = near + (far - near) * torch.linspace(0., 1., n_coarse + 1, device=device)
    mids = .5 * (edges[:, 1:] + edges[:, :-1])
    pts = rays_o[:, None] + rays_d[:, None] * mids[..., None]
    grid = ((pts - origin) / half)[..., [2, 1, 0]]
    imp, mask = torch.nn.functional.grid_sample(field, grid[None, None], align_corners=True)[0, :, 0]

    # Clip to the first..last bin inside M (keeps interior air such as lungs); rays missing M fall back to the box
    inside = (mask > .5).int()
    span = inside.cummax(-1).values & inside.flip(-1).cummax(-1).values.flip(-1)
    z_imp = sample_pdf(edges, imp * span, n_samples - n_uni, det=not perturb)

    return torch.sort(torch.cat([z_uni, z_imp.detach()], -1), -1)[0]
