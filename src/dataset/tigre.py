import torch
import pickle
import os
import sys
import numpy as np
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, sobel, binary_dilation
from torch.utils.data import DataLoader, Dataset


class ConeGeometry(object):
    """
    Cone beam CT geometry. Note that we convert to meter from millimeter.
    """

    def __init__(self, data):

        # VARIABLE                                          DESCRIPTION                    UNITS
        # -------------------------------------------------------------------------------------
        self.DSD = data["DSD"] / 1000  # Distance Source Detector      (m)
        self.DSO = data["DSO"] / 1000  # Distance Source Origin        (m)
        # Detector parameters
        self.nDetector = np.array(
            data["nDetector"]
        )  # number of pixels              (px)
        self.dDetector = (
            np.array(data["dDetector"]) / 1000
        )  # size of each pixel            (m)
        self.sDetector = (
            self.nDetector * self.dDetector
        )  # total size of the detector    (m)
        # Image parameters
        self.nVoxel = np.array(data["nVoxel"])  # number of voxels              (vx)
        self.dVoxel = (
            np.array(data["dVoxel"]) / 1000
        )  # size of each voxel            (m)
        self.sVoxel = self.nVoxel * self.dVoxel  # total size of the image       (m)

        # Offsets
        self.offOrigin = (
            np.array(data["offOrigin"]) / 1000
        )  # Offset of image from origin   (m)
        self.offDetector = (
            np.array(data["offDetector"]) / 1000
        )  # Offset of Detector            (m)

        # Auxiliary
        self.accuracy = data[
            "accuracy"
        ]  # Accuracy of FWD proj          (vx/sample)  # noqa: E501
        # Mode
        self.mode = data["mode"]  # parallel, cone                ...
        self.filter = data["filter"]


class TIGREDataset(Dataset):
    """
    TIGRE dataset.
    """

    def __init__(self, path, n_rays=1024, type="train", device="cuda", prior_path=None, use_rho_coordinate=False, use_anatomy_sampling=False, prior_minmax=True):
        super().__init__()
        with open(path, "rb") as handle:
            data = pickle.load(handle)

        self.geo = ConeGeometry(data)
        self.type = type
        self.n_rays = n_rays
        self.near, self.far = self.get_near_far(self.geo)

        if type == "train":
            self.projs = torch.tensor(
                data["train"]["projections"], dtype=torch.float32, device=device
            )
            angles = data["train"]["angles"]
            rays = self.get_rays(angles, self.geo, device)
            self.rays = torch.cat(
                [
                    rays,
                    torch.ones_like(rays[..., :1]) * self.near,
                    torch.ones_like(rays[..., :1]) * self.far,
                ],
                dim=-1,
            )
            self.n_samples = data["numTrain"]
            coords = torch.stack(
                torch.meshgrid(
                    torch.linspace(
                        0,
                        self.geo.nDetector[1] - 1,
                        self.geo.nDetector[1],
                        device=device,
                    ),
                    torch.linspace(
                        0,
                        self.geo.nDetector[0] - 1,
                        self.geo.nDetector[0],
                        device=device,
                    ),
                    indexing="ij",
                ),
                -1,
            )
            self.coords = torch.reshape(coords, [-1, 2])
            self.image = torch.tensor(data["image"], dtype=torch.float32, device=device)
            self.voxels = torch.tensor(
                self.get_voxels(self.geo), dtype=torch.float32, device=device
            )
        elif type == "val":
            self.projs = torch.tensor(
                data["val"]["projections"], dtype=torch.float32, device=device
            )
            angles = data["val"]["angles"]
            rays = self.get_rays(angles, self.geo, device)
            self.rays = torch.cat(
                [
                    rays,
                    torch.ones_like(rays[..., :1]) * self.near,
                    torch.ones_like(rays[..., :1]) * self.far,
                ],
                dim=-1,
            )
            self.n_samples = data["numVal"]
            self.image = torch.tensor(data["image"], dtype=torch.float32, device=device)
            self.voxels = torch.tensor(
                self.get_voxels(self.geo), dtype=torch.float32, device=device
            )

        self.prior_recon = None
        self.anatomy = None

        # Load prior data only if needed by either feature
        if prior_path:
            with open(prior_path, "rb") as f:
                prior_data = pickle.load(f)['prior_recon']

                # Smooth the prior to make it a softer constraint
                #from scipy.ndimage import gaussian_filter
                #prior_data = gaussian_filter(prior_data, sigma=1.0)  # Try 1.0, 1.5, 2.0

                if prior_minmax:
                    prior_normalized = (prior_data - prior_data.min()) / (prior_data.max() - prior_data.min())
                else:  # prior already in the data's attenuation units (ct_reconstruct.py --unit_scale --no_hu)
                    prior_normalized = np.clip(prior_data, 0.0, 1.0)
                self.prior_recon = torch.tensor(prior_normalized, dtype=torch.float32, device=device)
            if use_anatomy_sampling and type == "train":
                # Sampling field F (density + edges) and dilated body mask M from the blurred prior
                V = gaussian_filter(prior_normalized, sigma=1.0)
                G = np.sqrt(sum(sobel(V, axis=a) ** 2 for a in range(3)))
                imp = 0.3 * V / V.mean() + 0.7 * G / G.mean() + 1e-3
                M = binary_dilation(V > 0.1, iterations=3)
                field = torch.tensor(np.stack([imp, M]), dtype=torch.float32, device=device)[None]
                half = self.geo.sVoxel / 2 - self.geo.dVoxel / 2
                self.anatomy = tuple([field] + [torch.tensor(x, dtype=torch.float32, device=device) for x in (self.geo.offOrigin, half)])
            print(f"Loaded prior data - rho_coordinate: {use_rho_coordinate}, anatomy_sampling: {use_anatomy_sampling}")
        else:
            print("No prior path provided or features disabled - using default sampling")

    def __len__(self):
        return int(self.projs.shape[0])

    def __getitem__(self, index):
        if self.type == "train":
            projs_valid = (self.projs[index] > 0).flatten()
            coords_valid = self.coords[projs_valid]

            if self.anatomy is not None:
                # Ray mixture: 0.5 uniform + 0.5 projection-edge magnitude
                kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=self.projs.device)
                kernels = torch.stack([kx, kx.T])[:, None]
                g = F.conv2d(self.projs[index][None, None], kernels, padding=1)[0].norm(dim=0)
                g = g.flatten()[projs_valid]
                probs = 0.5 / g.numel() + 0.5 * g / (g.sum() + 1e-8)
                select_inds = torch.multinomial(probs, self.n_rays, replacement=False)
            else:
                select_inds = np.random.choice(
                    coords_valid.shape[0], size=[self.n_rays], replace=False
                )

            select_coords = coords_valid[select_inds].long()
            rays = self.rays[index, select_coords[:, 0], select_coords[:, 1]]
            projs = self.projs[index, select_coords[:, 0], select_coords[:, 1]]
            out = {
                "projs": projs,
                "rays": rays,
            }
            if self.prior_recon is not None:
                out["prior_recon"] = self.prior_recon

        elif self.type == "val":
            rays = self.rays[index]
            projs = self.projs[index]
            out = {
                "projs": projs,
                "rays": rays,
            }
            if self.prior_recon is not None:
                out["prior_recon"] = self.prior_recon

        return out

    def get_voxels(self, geo: ConeGeometry):
        """
        Get the voxels.
        """
        n1, n2, n3 = geo.nVoxel
        s1, s2, s3 = geo.sVoxel / 2 - geo.dVoxel / 2

        offOrigin = geo.offOrigin

        xyz = np.meshgrid(
            np.linspace(-s1, s1, n1),
            np.linspace(-s2, s2, n2),
            np.linspace(-s3, s3, n3),
            indexing="ij",
        )
        voxel = np.asarray(xyz).transpose([1, 2, 3, 0])
        voxel = voxel + offOrigin[None, None, None, :]
        return voxel

    def get_rays(self, angles, geo: ConeGeometry, device):
        """
        Get rays given one angle and x-ray machine geometry.
        """

        W, H = geo.nDetector
        DSD = geo.DSD
        rays = []

        for angle in angles:
            pose = torch.Tensor(self.angle2pose(geo.DSO, angle)).to(device)
            rays_o, rays_d = None, None
            if geo.mode == "cone":
                i, j = torch.meshgrid(
                    torch.linspace(0, W - 1, W, device=device),
                    torch.linspace(0, H - 1, H, device=device),
                    indexing="ij",
                )  # pytorch"s meshgrid has indexing="ij"
                uu = (i.t() + 0.5 - W / 2) * geo.dDetector[0] + geo.offDetector[0]
                vv = (j.t() + 0.5 - H / 2) * geo.dDetector[1] + geo.offDetector[1]
                dirs = torch.stack([uu / DSD, vv / DSD, torch.ones_like(uu)], -1)
                rays_d = torch.sum(
                    torch.matmul(pose[:3, :3], dirs[..., None]).to(device), -1
                )  # pose[:3, :3] *
                rays_o = pose[:3, -1].expand(rays_d.shape)
            elif geo.mode == "parallel":
                i, j = torch.meshgrid(
                    torch.linspace(0, W - 1, W, device=device),
                    torch.linspace(0, H - 1, H, device=device),
                    indexing="ij",
                )  # pytorch"s meshgrid has indexing="ij"
                uu = (i.t() + 0.5 - W / 2) * geo.dDetector[0] + geo.offDetector[0]
                vv = (j.t() + 0.5 - H / 2) * geo.dDetector[1] + geo.offDetector[1]
                dirs = torch.stack(
                    [torch.zeros_like(uu), torch.zeros_like(uu), torch.ones_like(uu)],
                    -1,
                )
                rays_d = torch.sum(
                    torch.matmul(pose[:3, :3], dirs[..., None]).to(device), -1
                )  # pose[:3, :3] *
                rays_o = torch.sum(
                    torch.matmul(
                        pose[:3, :3],
                        torch.stack([uu, vv, torch.zeros_like(uu)], -1)[..., None],
                    ).to(device),
                    -1,
                ) + pose[:3, -1].expand(rays_d.shape)

                # import open3d as o3d
                # from src.util.draw_util import plot_rays, plot_cube, plot_camera_pose
                # cube1 = plot_cube(np.zeros((3,1)), geo.sVoxel[...,np.newaxis])
                # cube2 = plot_cube(np.zeros((3,1)), np.ones((3,1))*geo.DSO*2)
                # rays1 = plot_rays(rays_d.cpu().detach().numpy(), rays_o.cpu().detach().numpy(), 2)
                # poseray = plot_camera_pose(pose.cpu().detach().numpy())
                # o3d.visualization.draw_geometries([cube1, cube2, rays1, poseray])

            else:
                raise NotImplementedError("Unknown CT scanner type!")
            rays.append(torch.concat([rays_o, rays_d], dim=-1))

        return torch.stack(rays, dim=0)

    def angle2pose(self, DSO, angle):
        phi1 = -np.pi / 2
        R1 = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(phi1), -np.sin(phi1)],
                [0.0, np.sin(phi1), np.cos(phi1)],
            ]
        )
        phi2 = np.pi / 2
        R2 = np.array(
            [
                [np.cos(phi2), -np.sin(phi2), 0.0],
                [np.sin(phi2), np.cos(phi2), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        R3 = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        rot = np.dot(np.dot(R3, R2), R1)
        trans = np.array([DSO * np.cos(angle), DSO * np.sin(angle), 0])
        T = np.eye(4)
        T[:-1, :-1] = rot
        T[:-1, -1] = trans
        return T

    def get_near_far(self, geo: ConeGeometry, tolerance=0.005):
        """
        Compute the near and far threshold.
        """
        dist1 = np.linalg.norm(
            [geo.offOrigin[0] - geo.sVoxel[0] / 2, geo.offOrigin[1] - geo.sVoxel[1] / 2]
        )
        dist2 = np.linalg.norm(
            [geo.offOrigin[0] - geo.sVoxel[0] / 2, geo.offOrigin[1] + geo.sVoxel[1] / 2]
        )
        dist3 = np.linalg.norm(
            [geo.offOrigin[0] + geo.sVoxel[0] / 2, geo.offOrigin[1] - geo.sVoxel[1] / 2]
        )
        dist4 = np.linalg.norm(
            [geo.offOrigin[0] + geo.sVoxel[0] / 2, geo.offOrigin[1] + geo.sVoxel[1] / 2]
        )
        dist_max = np.max([dist1, dist2, dist3, dist4])
        near = np.max([0, geo.DSO - dist_max - tolerance])
        far = np.min([geo.DSO * 2, geo.DSO + dist_max + tolerance])
        return near, far
