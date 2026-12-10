import torch


def render(rays, net, n_samples, perturb, netchunk, prior_recon=None, use_rho=False):
    """Predicted projection value of each ray: line integral of the density (Beer-Lambert)."""
    rays_o, rays_d, near, far = rays[..., :3], rays[..., 3:6], rays[..., 6:7], rays[..., 7:]
    t_vals = torch.linspace(0., 1., steps=n_samples, device=near.device)
    z_vals = (near * (1. - t_vals) + far * t_vals).expand([rays.shape[0], n_samples])
    if perturb:  # stratified sampling: one random sample per interval
        mids = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], -1)
        lower = torch.cat([z_vals[..., :1], mids], -1)
        z_vals = lower + (upper - lower) * torch.rand(z_vals.shape, device=lower.device)

    pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]  # [n_rays, n_samples, 3]
    bound = net.bound - 1e-6
    pts = pts.clamp(-bound, bound)  # as in NAF: samples are only clamped to the +-bound cube
    raw = run_network(pts, net, netchunk, prior_recon, use_rho)

    dists = z_vals[..., 1:] - z_vals[..., :-1]
    dists = torch.cat([dists, torch.Tensor([1e-10]).expand(dists[..., :1].shape).to(dists.device)], -1)
    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)
    return torch.sum(raw[..., 0] * dists, dim=-1)


def run_network(x, net, netchunk, prior_recon=None, use_rho=False):
    """Query the network in chunks. With use_rho (rho-NAF), the prior value at x is passed as an extra input."""
    x_flat = x.reshape(-1, x.shape[-1])
    rho = prior_lookup(x_flat, prior_recon, net.prior_box) if use_rho and prior_recon is not None else None
    out = torch.cat([net(x_flat[i:i + netchunk], None if rho is None else rho[i:i + netchunk])
                     for i in range(0, x_flat.shape[0], netchunk)], 0)
    return out.reshape(list(x.shape[:-1]) + [out.shape[-1]])


def prior_lookup(x, prior, box):
    """Prior value at world coordinates x (nearest voxel)."""
    origin, half = box  # box spanned by the outermost voxel centres
    c = (x - origin) / (2 * half) + 0.5
    n = torch.tensor(prior.shape, device=x.device) - 1
    idx = (c * n).round().long().clamp(torch.zeros_like(n), n)
    return prior[idx[:, 0], idx[:, 1], idx[:, 2]]
