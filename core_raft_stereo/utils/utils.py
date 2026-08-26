import torch
import torch.nn.functional as F
import numpy as np
from scipy import interpolate


class InputPadder:
    """ Pads images such that dimensions are divisible by 8 """
    def __init__(self, dims, mode='sintel', divis_by=8):
        self.ht, self.wd = dims[-2:]
        pad_ht = (((self.ht // divis_by) + 1) * divis_by - self.ht) % divis_by
        pad_wd = (((self.wd // divis_by) + 1) * divis_by - self.wd) % divis_by
        if mode == 'sintel':
            self._pad = [pad_wd//2, pad_wd - pad_wd//2, pad_ht//2, pad_ht - pad_ht//2]
        else:
            self._pad = [pad_wd//2, pad_wd - pad_wd//2, 0, pad_ht]

    def pad(self, *inputs):
        assert all((x.ndim == 4) for x in inputs)
        return [F.pad(x, self._pad, mode='replicate') for x in inputs]

    def unpad(self, x):
        assert x.ndim == 4
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht-self._pad[3], self._pad[0], wd-self._pad[1]]
        return x[..., c[0]:c[1], c[2]:c[3]]

def forward_interpolate(flow):
    flow = flow.detach().cpu().numpy()
    dx, dy = flow[0], flow[1]

    ht, wd = dx.shape
    x0, y0 = np.meshgrid(np.arange(wd), np.arange(ht))

    x1 = x0 + dx
    y1 = y0 + dy

    x1 = x1.reshape(-1)
    y1 = y1.reshape(-1)
    dx = dx.reshape(-1)
    dy = dy.reshape(-1)

    valid = (x1 > 0) & (x1 < wd) & (y1 > 0) & (y1 < ht)
    x1 = x1[valid]
    y1 = y1[valid]
    dx = dx[valid]
    dy = dy[valid]

    flow_x = interpolate.griddata(
        (x1, y1), dx, (x0, y0), method='nearest', fill_value=0)

    flow_y = interpolate.griddata(
        (x1, y1), dy, (x0, y0), method='nearest', fill_value=0)

    flow = np.stack([flow_x, flow_y], axis=0)
    return torch.from_numpy(flow).float()


def bilinear_sampler(img, coords, mode='bilinear', mask=False):
    """ Wrapper for grid_sample, uses pixel coordinates """
    H, W = img.shape[-2:]
    xgrid, ygrid = coords.split([1,1], dim=-1)
    xgrid = 2*xgrid/(W-1) - 1
    if H > 1:
        ygrid = 2*ygrid/(H-1) - 1

    grid = torch.cat([xgrid, ygrid], dim=-1)
    img = F.grid_sample(img, grid, align_corners=True)

    if mask:
        mask = (xgrid > -1) & (ygrid > -1) & (xgrid < 1) & (ygrid < 1)
        return img, mask.float()

    return img


def coords_grid(batch, ht, wd):
    coords = torch.meshgrid(torch.arange(ht), torch.arange(wd))
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].repeat(batch, 1, 1, 1)


def upflow8(flow, mode='bilinear'):
    new_size = (8 * flow.shape[2], 8 * flow.shape[3])
    return  8 * F.interpolate(flow, size=new_size, mode=mode, align_corners=True)

def gauss_blur(input, N=5, std=1):
    B, D, H, W = input.shape
    x, y = torch.meshgrid(torch.arange(N).float() - N//2, torch.arange(N).float() - N//2)
    unnormalized_gaussian = torch.exp(-(x.pow(2) + y.pow(2)) / (2 * std ** 2))
    weights = unnormalized_gaussian / unnormalized_gaussian.sum().clamp(min=1e-4)
    weights = weights.view(1,1,N,N).to(input)
    output = F.conv2d(input.reshape(B*D,1,H,W), weights, padding=N//2)
    return output.view(B, D, H, W)




# 视差图转xyzmap图（这种方法更好，更快！）
# (720, 1280)图像，循环100次，用时0.77秒
# 输入参数：
    # disparity_image：视差图
    # color_image：视差图对应的彩色图
    # K：相机的内参矩阵
    # B：双目相机的基线距离
    # min_dist：近端截断阈值
    # max_dist：远端截断阈值
# 输出参数：
    # xyz_map：xyz_map。尺寸与视差图相同
    # depth_map：深度图。尺寸与视差图相同
    # points：输出的点云
    # colors：每个点云对应的颜色
# @jit(nopython=True)
def getXyzmapFromDisparity(
    disparity_image,
    rgb_image,
    K,
    B,
    min_dist=0.0,
    max_dist=65535.0,
):
    # --------- 参数/输入预处理（尽量少做拷贝，保证高效）---------
    fx = float(K[0][0])
    fy = float(K[1][1])
    cx = float(K[0][2])
    cy = float(K[1][2])

    # 视差图转numpy数组
    disparity = np.asarray(disparity_image)

    # # 视差图转float32类型
    # # copy=False：尽量不要复制数据；如果 disparity 本来已经是 float32，它通常会返回同一个数组（或不产生拷贝）。如果不是 float32，那就还是需要转换，内部会产生一份新的 float32 数据。
    # d = disparity.astype(np.float32, copy=False)

    # 视差图转float32类型
    # copy=False：尽量不要复制数据；如果 disparity 本来已经是 float32，它通常会返回同一个数组（或不产生拷贝）。如果不是 float32，那就还是需要转换，内部会产生一份新的 float32 数据。
    # squeeze：把 (1,H,W)/(H,W,1) 等多余单维压掉，保证得到 (H,W)
    d = np.squeeze(disparity).astype(np.float32, copy=False)
    # # 视差图shape
    # if d.ndim != 2:
    #     raise ValueError(f"disparity_image 期望是 2D (H,W)，但得到形状: {d.shape}")

    # 声明视差图尺寸必须与rgb_image尺寸一致
    assert d.shape[:2] == rgb_image.shape[:2], f"disparity_image 尺寸与 rgb_image 尺寸不一致: disparity={d.shape}, rgb={rgb_image.shape}"


    height, width = d.shape

    # --------- disparity -> depth(Z) / 坐标(X,Y)（全向量化，无 Python for 循环）---------
    # stereo: Z = fx * B / d,  X = (u - cx) * Z / fx,  Y = (v - cy) * Z / fy
    # 为了进一步省算：inv_d = 1/d, 则 scale = B*inv_d
    #   Z = fx * scale
    #   X = (u - cx) * scale
    #   Y = (v - cy) * (fx/fy) * scale
    mask_d = (d > 1e-6) & np.isfinite(d)
    inv_d = np.zeros((height, width), dtype=np.float32)
    # 只计算有效视差对应的倒数，其他位置为0
    np.divide(1.0, d, out=inv_d, where=mask_d)

    # 预先计算一次Z
    Z = (fx * B) * inv_d

    # 必须同时满足：视差有效（d>0）且深度在范围内；否则 min_dist=0 时会把无效像素(Z=0)误判为有效
    mask_valid = (Z >= float(min_dist)) & (Z <= float(max_dist)) # & mask_d & np.isfinite(Z)

    # 【方法1】速度较慢，因为有~mask_valid
    # # 把无效视差置 0，后面计算出来的 xyz 也会自动是 0（更适合画图/点云筛选）
    # inv_d[~mask_valid] = 0.0
    # # 关键修复：Z 必须与 inv_d 同步更新，否则会出现无效像素深度仍是旧值（速度快）
    # Z = (fx * B) * inv_d
    # # 只对无效位置置零，避免对整张图额外做一次全量乘法（速度慢）
    # # Z[~mask_valid] = 0.0

    # 【方法2】速度较快，因为没有~mask_valid
    # 将无效位置置零：用元素乘法避免布尔索引赋值的 scatter 开销（通常更快）
    inv_d *= mask_valid
    Z *= mask_valid


    scale = B * inv_d  # B / d

    # 用广播代替 meshgrid，减少内存峰值
    u_minus_cx = (np.arange(width, dtype=np.float32) - cx)[None, :]
    v_minus_cy = (np.arange(height, dtype=np.float32) - cy)[:, None]

    X = u_minus_cx * scale
    Y = v_minus_cy * (fx / fy) * scale

    # 创建xyz_map
    xyz_map = np.empty((height, width, 3), dtype=np.float32)
    xyz_map[..., 0] = X
    xyz_map[..., 1] = Y
    xyz_map[..., 2] = Z

    # 创建depth_map
    depth_map = Z

    # 创建points和colors
    points = xyz_map.reshape(-1, 3)#[mask_valid]
    colors = rgb_image.reshape(-1, 3)#[mask_valid]

    return xyz_map, depth_map, points, colors
