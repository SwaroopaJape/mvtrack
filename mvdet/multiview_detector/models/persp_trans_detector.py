import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.geometry.transform import warp_perspective
from torchvision.models.vgg import vgg11
from multiview_detector.models.resnet import resnet18

import matplotlib.pyplot as plt


class PerspTransDetector(nn.Module):
    def __init__(self, dataset, arch='resnet18', device='cuda:0'):
        super().__init__()
        self.device = device
        self.num_cam = dataset.num_cam
        self.img_shape, self.reducedgrid_shape = dataset.img_shape, dataset.reducedgrid_shape
        imgcoord2worldgrid_matrices = self.get_imgcoord2worldgrid_matrices(dataset.base.intrinsic_matrices,
                                                                           dataset.base.extrinsic_matrices,
                                                                           dataset.base.worldgrid2worldcoord_mat)
        self.coord_map = self.create_coord_map(self.reducedgrid_shape + [1])
        # img
        self.upsample_shape = list(map(lambda x: int(x / dataset.img_reduce), self.img_shape))
        img_reduce = np.array(self.img_shape) / np.array(self.upsample_shape)
        img_zoom_mat = np.diag(np.append(img_reduce, [1]))
        # map
        map_zoom_mat = np.diag(np.append(np.ones([2]) / dataset.grid_reduce, [1]))
        # projection matrices: img feat -> map feat
        self.proj_mats = [torch.from_numpy(map_zoom_mat @ imgcoord2worldgrid_matrices[cam] @ img_zoom_mat)
                          for cam in range(self.num_cam)]
        # float64 (num_cam, 3, 3) BEV cell -> image-feature pixel, and the feature -> full-res image pixel zoom,
        # used to build per-sample grids when the images were cropped (--aug).
        self.bev2feat_mats = torch.linalg.inv(torch.stack(self.proj_mats))
        self.img_zoom_mat = torch.from_numpy(img_zoom_mat)
        # Precomputed BEV->image sampling grids (num_cam, H, W, 2), fp32; derived from calibration, so not saved.
        grids, self.valid_masks = self.create_sampling_grids()
        self.register_buffer('sampling_grids', grids.to(self.device), persistent=False)

        if arch == 'vgg11':
            base = vgg11().features
            base[-1] = nn.Sequential()
            base[-4] = nn.Sequential()
            split = 10
            self.base_pt1 = base[:split].to(self.device)
            self.base_pt2 = base[split:].to(self.device)
            out_channel = 512
        elif arch == 'resnet18':
            base = nn.Sequential(*list(resnet18(replace_stride_with_dilation=[False, True, True]).children())[:-2])
            split = 7
            self.base_pt1 = base[:split].to(self.device)
            self.base_pt2 = base[split:].to(self.device)
            out_channel = 512
        else:
            raise Exception('architecture currently support [vgg11, resnet18]')
        self.base_out_channel = out_channel
        # 2.5cm -> 0.5m: 20x
        self.img_classifier = nn.Sequential(nn.Conv2d(out_channel, 64, 1), nn.ReLU(),
                                            nn.Conv2d(64, 2, 1, bias=False)).to(self.device)
        self.map_classifier = nn.Sequential(nn.Conv2d(out_channel * self.num_cam + 2, 512, 3, padding=1), nn.ReLU(),
                                            # nn.Conv2d(512, 512, 5, 1, 2), nn.ReLU(),
                                            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(),
                                            nn.Conv2d(512, 1, 3, padding=4, dilation=4, bias=False)).to(self.device)
        pass

    def forward(self, imgs, visualize=False, view_mask=None, img_affine=None, flip=None):
        # view_mask (B, N) bool: False views contribute zero BEV features (DropView). A view dropped for the
        # whole batch skips the backbone and returns None in imgs_result.
        # img_affine (B, N, 3, 3): per-view full-res image affine (original px -> augmented px); None uses
        # the precomputed grids.
        # flip (B,) bool: flip the warped BEV features along the map width, before the coord map is added.
        B, N, C, H, W = imgs.shape
        assert N == self.num_cam
        if img_affine is not None:
            with torch.autocast('cuda', enabled=False):
                sample_grids = self.affine_sampling_grids(img_affine)
        if view_mask is not None:
            view_mask = view_mask.to(self.device).bool()
        world_features = []
        imgs_result = []
        for cam in range(self.num_cam):
            if view_mask is not None and not view_mask[:, cam].any():
                imgs_result.append(None)
                world_features.append(torch.zeros([B, self.base_out_channel] + self.reducedgrid_shape,
                                                  device=self.device))
                continue
            img_feature = self.base_pt1(imgs[:, cam].to(self.device))
            img_feature = self.base_pt2(img_feature.to(self.device))
            img_feature = F.interpolate(img_feature, self.upsample_shape, mode='bilinear')
            img_res = self.img_classifier(img_feature.to(self.device))
            imgs_result.append(img_res)
            # Sample the precomputed grid in fp32; cells behind the camera or on its horizon read zero padding.
            with torch.autocast('cuda', enabled=False):
                if img_affine is not None:
                    grid = sample_grids[:, cam]
                else:
                    grid = self.sampling_grids[cam:cam + 1].expand(B, -1, -1, -1)
                world_feature = F.grid_sample(img_feature.to(self.device).float(), grid, mode='bilinear',
                                              padding_mode='zeros', align_corners=True)
            if view_mask is not None:
                world_feature = world_feature * view_mask[:, cam].view(B, 1, 1, 1).float()
            if visualize:
                plt.imshow(torch.norm(img_feature[0].detach(), dim=0).cpu().numpy())
                plt.show()
                plt.imshow(torch.norm(world_feature[0].detach(), dim=0).cpu().numpy())
                plt.show()
            world_features.append(world_feature.to(self.device))

        if flip is not None:
            flip = flip.to(self.device).bool()
            world_features = [torch.where(flip.view(B, 1, 1, 1), f.flip(-1), f) for f in world_features]
        map_result = self.bev_head(world_features, B, visualize)

        if visualize:
            plt.imshow(torch.norm(map_result[0].detach(), dim=0).cpu().numpy())
            plt.show()
        return map_result, imgs_result

    def precomputed_world_feature(self, img, cam):
        # Backbone + warp of one view (B, 3, H, W) with the precomputed grid, as in forward() without --aug.
        # Returns the fp32 BEV feature (B, C, 120, 360). Used by infer.py to warp each view once per frame.
        B = img.shape[0]
        img_feature = self.base_pt1(img.to(self.device))
        img_feature = self.base_pt2(img_feature.to(self.device))
        img_feature = F.interpolate(img_feature, self.upsample_shape, mode='bilinear')
        with torch.autocast('cuda', enabled=False):
            grid = self.sampling_grids[cam:cam + 1].expand(B, -1, -1, -1)
            return F.grid_sample(img_feature.to(self.device).float(), grid, mode='bilinear',
                                 padding_mode='zeros', align_corners=True)

    def bev_head(self, world_features, B, visualize=False):
        # Per-view BEV features (list of num_cam tensors (B, C, 120, 360)) -> occupancy map (B, 1, 120, 360).
        world_features = torch.cat(world_features + [self.coord_map.repeat([B, 1, 1, 1]).to(self.device)], dim=1)
        if visualize:
            plt.imshow(torch.norm(world_features[0].detach(), dim=0).cpu().numpy())
            plt.show()
        map_result = self.map_classifier(world_features.to(self.device))
        return F.interpolate(map_result, self.reducedgrid_shape, mode='bilinear')

    def create_sampling_grids(self):
        # Same semantics as kornia.warp_perspective(feat, proj_mat, reducedgrid_shape) with its default
        # align_corners=True: proj_mat maps image-feature pixels (src) to BEV cells (dst), so each BEV cell
        # (x=col, y=row) samples the feature map at inv(proj_mat) @ (x, y, 1), dehomogenized.
        return grids_from_bev2feat(self.bev2feat_mats, self.reducedgrid_shape, self.upsample_shape)

    def affine_sampling_grids(self, img_affine):
        # Per-sample grids for augmented images. img_affine A (B, N, 3, 3) maps original image px to augmented
        # image px; in feature px it is Z^-1 A Z (Z = img_zoom_mat), so BEV -> augmented feature px is
        # Z^-1 A Z inv(proj_mat), i.e. A applied after the BEV -> image homography H.
        B, N = img_affine.shape[:2]
        dev = img_affine.device
        zoom = self.img_zoom_mat.to(dev)
        feat_affine = torch.linalg.inv(zoom) @ img_affine.double() @ zoom
        bev2feat = feat_affine @ self.bev2feat_mats.to(dev).unsqueeze(0)
        grids, _ = grids_from_bev2feat(bev2feat.reshape(B * N, 3, 3), self.reducedgrid_shape, self.upsample_shape)
        return grids.reshape(B, N, *grids.shape[1:])

    def get_imgcoord2worldgrid_matrices(self, intrinsic_matrices, extrinsic_matrices, worldgrid2worldcoord_mat):
        projection_matrices = {}
        for cam in range(self.num_cam):
            worldcoord2imgcoord_mat = intrinsic_matrices[cam] @ np.delete(extrinsic_matrices[cam], 2, 1)

            worldgrid2imgcoord_mat = worldcoord2imgcoord_mat @ worldgrid2worldcoord_mat
            imgcoord2worldgrid_mat = np.linalg.inv(worldgrid2imgcoord_mat)
            # image of shape C,H,W (C,N_row,N_col); indexed as x,y,w,h (x,y,n_col,n_row)
            # matrix of shape N_row, N_col; indexed as x,y,n_row,n_col
            permutation_mat = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
            projection_matrices[cam] = permutation_mat @ imgcoord2worldgrid_mat
            pass
        return projection_matrices

    def create_coord_map(self, img_size, with_r=False):
        H, W, C = img_size
        grid_x, grid_y = np.meshgrid(np.arange(W), np.arange(H))
        grid_x = torch.from_numpy(grid_x / (W - 1) * 2 - 1).float()
        grid_y = torch.from_numpy(grid_y / (H - 1) * 2 - 1).float()
        ret = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
        if with_r:
            rr = torch.sqrt(torch.pow(grid_x, 2) + torch.pow(grid_y, 2)).view([1, 1, H, W])
            ret = torch.cat([ret, rr], dim=1)
        return ret


def grids_from_bev2feat(bev2feat, dst_shape, src_shape, w_eps=1e-6, invalid=-2.0):
    # bev2feat (K, 3, 3) float64: homogeneous BEV cell (col, row, 1) -> feature px. Returns fp32 grids
    # (K, H, W, 2) normalized the align_corners=True way, and valid masks (K, H, W).
    H, W = dst_shape
    h_src, w_src = src_shape
    dev = bev2feat.device
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64, device=dev),
                            torch.arange(W, dtype=torch.float64, device=dev), indexing='ij')
    dst = torch.stack([xs, ys, torch.ones_like(xs)], dim=0).reshape(3, -1)
    src = bev2feat.double() @ dst
    # w is the camera depth up to a positive scale: keep cells in front of the camera, off the horizon.
    w = src[:, 2]
    valid = w > w_eps
    safe_w = torch.where(valid, w, torch.ones_like(w))
    gx = src[:, 0] / safe_w / (w_src - 1) * 2 - 1
    gy = src[:, 1] / safe_w / (h_src - 1) * 2 - 1
    # Invalid cells go outside [-1, 1] so zero padding gives exactly 0; far-out coords read only padding
    # either way, so clipping just keeps them a sane size for grid_sample.
    gx = torch.where(valid, gx, torch.full_like(gx, invalid)).clamp(-2.0, 2.0)
    gy = torch.where(valid, gy, torch.full_like(gy, invalid)).clamp(-2.0, 2.0)
    grids = torch.stack([gx, gy], dim=-1).reshape(-1, H, W, 2).float()
    return grids, valid.reshape(-1, H, W)


def kornia_warp(model, img_feature, cam):
    # The original kornia warp, kept only to check create_sampling_grids against it.
    B = img_feature.shape[0]
    proj_mat = model.proj_mats[cam].repeat([B, 1, 1]).float().to(img_feature.device)
    with torch.autocast('cuda', enabled=False):
        return warp_perspective(img_feature.float(), proj_mat, model.reducedgrid_shape)


def test():
    from multiview_detector.datasets.frameDataset import frameDataset
    from multiview_detector.datasets.Wildtrack import Wildtrack
    from multiview_detector.datasets.MultiviewX import MultiviewX
    import torchvision.transforms as T
    from torch.utils.data import DataLoader

    transform = T.Compose([T.Resize([720, 1280]),  # H,W
                           T.ToTensor(),
                           T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    dataset = frameDataset(Wildtrack(os.path.expanduser('~/Data/Wildtrack')), transform=transform)
    dataloader = DataLoader(dataset, 1, False, num_workers=0)
    imgs, map_gt, imgs_gt, frame = next(iter(dataloader))
    model = PerspTransDetector(dataset)
    map_res, img_res = model(imgs, visualize=True)
    pass


if __name__ == '__main__':
    test()
