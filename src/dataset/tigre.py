import pickle
import numpy as np
import torch
from torch.utils.data import Dataset


class ConeGeometry:
    """Cone-beam geometry from the data pickle, converted from mm to m."""

    def __init__(self, data):
        self.DSD = data["DSD"] / 1000  # source-detector distance
        self.DSO = data["DSO"] / 1000  # source-origin distance
        self.nDetector = np.array(data["nDetector"])  # detector pixels
        self.dDetector = np.array(data["dDetector"]) / 1000  # pixel size
        self.nVoxel = np.array(data["nVoxel"])  # voxels per axis
        self.dVoxel = np.array(data["dVoxel"]) / 1000  # voxel size
        self.sVoxel = self.nVoxel * self.dVoxel  # volume size
        self.offOrigin = np.array(data["offOrigin"]) / 1000  # volume offset
        self.offDetector = np.array(data["offDetector"]) / 1000  # detector offset


class TIGREDataset(Dataset):
    """Projections, rays and GT volume of one scan; optionally a prior volume on the same grid."""

    def __init__(self, path, n_rays=1024, type="train", device="cuda", prior_path=None, prior_minmax=True):
        super().__init__()
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.geo = ConeGeometry(data)
        self.type, self.n_rays = type, n_rays
        near, far = self.get_near_far(self.geo)

        self.projs = torch.tensor(data[type]["projections"], dtype=torch.float32, device=device)
        rays = self.get_rays(data[type]["angles"], self.geo, device)
        self.rays = torch.cat([rays, torch.ones_like(rays[..., :1]) * near, torch.ones_like(rays[..., :1]) * far], dim=-1)
        if type == "train":
            H, W = self.geo.nDetector[1], self.geo.nDetector[0]
            coords = torch.stack(torch.meshgrid(torch.linspace(0, H - 1, H, device=device),
                                                torch.linspace(0, W - 1, W, device=device), indexing="ij"), -1)
            self.coords = coords.reshape(-1, 2)
        else:
            self.image = torch.tensor(data["image"], dtype=torch.float32, device=device)
            self.voxels = torch.tensor(self.get_voxels(self.geo), dtype=torch.float32, device=device)

        self.prior_recon = None
        if prior_path:
            with open(prior_path, "rb") as f:
                prior = pickle.load(f)["prior_recon"]
            # min-max to [0, 1], or clip if the prior is already in the data's attenuation units
            prior = (prior - prior.min()) / (prior.max() - prior.min()) if prior_minmax else np.clip(prior, 0.0, 1.0)
            self.prior_recon = torch.tensor(prior, dtype=torch.float32, device=device)

    def __len__(self):
        return int(self.projs.shape[0])

    def __getitem__(self, index):
        if self.type == "train":  # n_rays random detector pixels with a nonzero projection value
            coords_valid = self.coords[(self.projs[index] > 0).flatten()]
            select = coords_valid[np.random.choice(coords_valid.shape[0], size=[self.n_rays], replace=False)].long()
            out = {"projs": self.projs[index, select[:, 0], select[:, 1]], "rays": self.rays[index, select[:, 0], select[:, 1]]}
        else:
            out = {"projs": self.projs[index], "rays": self.rays[index]}
        if self.prior_recon is not None:
            out["prior_recon"] = self.prior_recon
        return out

    def get_voxels(self, geo):
        """World coordinates of all voxel centres, [n1, n2, n3, 3]."""
        n1, n2, n3 = geo.nVoxel
        s1, s2, s3 = geo.sVoxel / 2 - geo.dVoxel / 2
        xyz = np.meshgrid(np.linspace(-s1, s1, n1), np.linspace(-s2, s2, n2), np.linspace(-s3, s3, n3), indexing="ij")
        return np.asarray(xyz).transpose([1, 2, 3, 0]) + geo.offOrigin[None, None, None, :]

    def get_rays(self, angles, geo, device):
        """Cone-beam rays (origin, direction) for every detector pixel and angle, [n_angles, H, W, 6]."""
        W, H = geo.nDetector
        rays = []
        for angle in angles:
            pose = torch.Tensor(self.angle2pose(geo.DSO, angle)).to(device)
            i, j = torch.meshgrid(torch.linspace(0, W - 1, W, device=device), torch.linspace(0, H - 1, H, device=device), indexing="ij")
            uu = (i.t() + 0.5 - W / 2) * geo.dDetector[0] + geo.offDetector[0]
            vv = (j.t() + 0.5 - H / 2) * geo.dDetector[1] + geo.offDetector[1]
            dirs = torch.stack([uu / geo.DSD, vv / geo.DSD, torch.ones_like(uu)], -1)
            rays_d = torch.sum(torch.matmul(pose[:3, :3], dirs[..., None]).to(device), -1)
            rays_o = pose[:3, -1].expand(rays_d.shape)
            rays.append(torch.concat([rays_o, rays_d], dim=-1))
        return torch.stack(rays, dim=0)

    def angle2pose(self, DSO, angle):
        """Source pose (4x4) at a gantry angle (TIGRE convention)."""
        phi1, phi2 = -np.pi / 2, np.pi / 2
        R1 = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(phi1), -np.sin(phi1)], [0.0, np.sin(phi1), np.cos(phi1)]])
        R2 = np.array([[np.cos(phi2), -np.sin(phi2), 0.0], [np.sin(phi2), np.cos(phi2), 0.0], [0.0, 0.0, 1.0]])
        R3 = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:-1, :-1] = np.dot(np.dot(R3, R2), R1)
        T[:-1, -1] = np.array([DSO * np.cos(angle), DSO * np.sin(angle), 0])
        return T

    def get_near_far(self, geo, tolerance=0.005):
        """Ray start/end distances from the source that cover the volume."""
        o, s = geo.offOrigin, geo.sVoxel / 2
        dist_max = max(np.linalg.norm([o[0] + a * s[0], o[1] + b * s[1]]) for a in (-1, 1) for b in (-1, 1))
        return max(0, geo.DSO - dist_max - tolerance), min(geo.DSO * 2, geo.DSO + dist_max + tolerance)
