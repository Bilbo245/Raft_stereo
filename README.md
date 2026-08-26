# Gemini 335L + 蒸馏 RAFT-Stereo 3D 还原包

这个文件夹可以独立于外层训练工程运行。它包含 E040 纯模型参数、最小 RAFT 推理源码、相机
标定、Orbbec 取流程序、深度换算和 PLY 点云导出程序。

完整训练、消融、验证集和封存测试结果见
[`docs/FINAL_DISTILLATION_REPORT.md`](docs/FINAL_DISTILLATION_REPORT.md)。

当前实现的是**单帧双目 3D 点云**：每一对同步左右红外图产生一张视差图、一张深度图和一个
点云。它还不是多帧融合系统；移动相机后若要把多帧合并成一个完整物体，需要下一阶段加入位姿
估计、点云配准或 SLAM。

## 1. 文件结构

```text
Gemini335L_RAFTStereo_3D/
├── model/                         E040 纯权重和模型元数据
├── core_raft_stereo/              推理需要的最小 RAFT 源码
├── sample/                        已保存的 Gemini 左右红外图
├── calibration.json               当前 Gemini 335L 标定
├── docs/FINAL_DISTILLATION_REPORT.md  完整蒸馏实验报告
├── check_environment.py           环境、哈希和模型加载检查
├── run_saved_pair.py              不连接相机的完整离线检查
├── run_camera.py                  真实相机采集、推理和点云保存
├── reconstruction.py              视差、深度和点云几何函数
├── view_pointcloud.py             Open3D 点云查看器
├── MODEL_CARD.md                  权重来源、指标和限制
└── outputs/                        运行后自动创建，不提交 Git
```

仓库包含约 37.8 MiB 的 E040 纯模型参数，以便克隆后直接运行。`outputs/`、SDK 日志、数据集、
教师模型和训练 checkpoint 不进入仓库。

## 2. 第一次运行

打开 VS Code 终端：

```bash
conda activate foundation-raft
cd /home/zhy-compute/20260731_FondationPose专项示例/Gemini335L_RAFTStereo_3D
python check_environment.py
```

正常时最后会显示 `"status": "OK"`、GPU 名称、权重哈希和参数量。检查相机是否也能被 SDK
发现：

```bash
python check_environment.py --camera
```

检查几何换算和权重完整性：

```bash
python -m unittest test_package.py -v
```

如果移动、复制或下载过整个文件夹，可以核对包内所有固定文件：

```bash
sha256sum -c PACKAGE_MANIFEST.sha256
```

全部显示 `OK` 才说明程序、标定、样例和模型权重均未损坏。

本机已经配置好主要依赖。换电脑时可安装普通依赖：

```bash
pip install -r requirements.txt
```

PyTorch 必须另外安装与显卡和 CUDA 匹配的版本。不要为了安装 requirements 而覆盖本机已经正常
工作的 `torch 2.11.0+cu128`。

## 3. 先跑离线样例

这一步不需要连接相机，用包内左右图检查权重、网络、深度公式和 PLY 保存：

```bash
python run_saved_pair.py
```

结果位于 `outputs/saved_pair/`。查看点云：

```bash
python view_pointcloud.py outputs/saved_pair/cloud.ply
```

## 4. 运行真实 Gemini 335L

真实实时实验请使用 USB 3.x 端口和数据线。程序检测到 USB2 时会警告；640x480@30 有时仍能
取流，但可能丢帧或无法稳定同步，不适合作为正式实验条件。

开始连续运行：

```bash
python run_camera.py
```

也可以使用快捷入口：

```bash
./run.sh
```

在这台电脑上，`run.sh` 会自动找到现有的 `foundation-raft` 环境，因此即使当前终端忘记执行
`conda activate` 也能运行。换电脑后可以明确指定 Python：

```bash
PYTHON_BIN=/path/to/conda/env/bin/python ./run.sh
```

窗口从左到右显示左红外、视差伪彩色、深度伪彩色。按键：

- `S`：立即保存当前帧的完整 3D 结果。
- `Q` 或 `Esc`：停止并安全关闭相机。

默认每 30 帧自动保存一次。先做 300 帧实验：

```bash
python run_camera.py \
  --frames 300 \
  --save-every 30 \
  --output outputs/known_plane_0500mm
```

无显示器运行：

```bash
python run_camera.py --no-display --frames 300 --save-every 30
```

常用参数：

- `--min-depth 0.15`：保留的最近深度，单位米。
- `--max-depth 5.0`：保留的最远深度，单位米。
- `--point-stride 2`：点云每隔 2 个像素采样一次；改为 1 得到最密点云。
- `--iterations 7`：RAFT 更新次数；保持 7 才与实验报告一致。
- `--emitter on/off/unchanged`：开启、关闭或不修改红外投射器。

## 5. 每个保存目录的内容

```text
frame_000000/
├── left_ir.png                 原始左红外图，uint8
├── right_ir.png                原始右红外图，uint8
├── disparity_px.npy            浮点视差，单位 pixel
├── depth_m.npy                 浮点深度，单位 meter
├── depth_mm.png                16 位深度图，单位 millimeter
├── cloud.ply                   带灰度颜色的二进制点云
├── disparity_preview.png       仅用于观察，不能作为原始数值
├── depth_preview.png           仅用于观察，不能作为原始数值
├── preview.png                 左图、视差、深度拼图
└── frame_info.json             时间戳、时延、有效率和几何参数
```

Python 读取数值：

```python
import numpy as np

disparity = np.load("outputs/saved_pair/disparity_px.npy")
depth_m = np.load("outputs/saved_pair/depth_m.npy")
print(disparity.shape, depth_m.shape)
```

MATLAB 读取毫米深度图：

```matlab
depth_mm = imread('outputs/saved_pair/depth_mm.png');
depth_m = single(depth_mm) / 1000;
imagesc(depth_m); axis image; colorbar;
```

MATLAB 默认不能直接读取 NumPy `.npy`，初期建议使用 `depth_mm.png`；PLY 可以使用 MATLAB 的
`pcread` 或 CloudCompare 打开。

## 6. 3D 坐标含义

点云使用左相机坐标系：

```text
+X：图像右方
+Y：图像下方
+Z：相机前方
单位：米
```

计算公式：

```text
Z = fx * baseline / disparity
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
```

本包标定只适用于 Gemini 335L 序列号 `CP2H163000Y1` 的 `640x480 @ 30 FPS Y8`。左右图必须是
已极线校正的顺序，不能交换。

## 7. 第一轮真实实验建议

1. 相机固定不动，正对纹理充足的平面。
2. 用卷尺分别放在 0.5 m、1.0 m、1.5 m，目录名写入真实距离。
3. 每个距离保存至少 10 帧，观察中心区域深度中位数和帧间波动。
4. 再测试弱纹理、反光、物体边缘、远距离和运动场景。
5. 保留原始左右图。以后改算法时可以用完全相同的数据重新计算，保证比较公平。

FSD 是 RGB 合成数据，当前相机是 Y8 红外。没有外部真实深度 GT 时，点云看起来平滑不等于
绝对深度准确；正式结论必须使用已知距离、标定物或可靠深度真值进行核对。
