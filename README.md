# Gemini 335L + 蒸馏 RAFT-Stereo 3D 还原包

这个文件夹可以独立于外层训练工程运行。它包含 E040 纯模型参数、最小 RAFT 推理源码、相机
标定、Orbbec 取流程序、深度换算和 PLY 点云导出程序。

完整训练、消融、验证集和封存测试结果见
[`docs/FINAL_DISTILLATION_REPORT.md`](docs/FINAL_DISTILLATION_REPORT.md)。

默认入口实现**实时多帧点云融合**：每一对同步左右红外图先产生视差和深度，随后用相邻帧 ICP
估计相机运动，将点云变换到第一帧坐标系，并用体素降采样融合。实时模式只在内存中显示地图，
不保存 PNG、NPY 或 PLY。另行保留了单帧保存入口，便于定量实验和排错。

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
├── run_live_fusion.py             默认入口：实时融合，只显示、不保存
├── fusion.py                      ICP 位姿估计和体素地图融合
├── run_camera.py                  可选入口：逐帧结果保存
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

## 4. 实时显示融合点云（默认）

真实实时实验请使用 USB 3.x 端口和数据线。程序检测到 USB2 时会警告；640x480@30 有时仍能
取流，但可能丢帧或无法稳定同步，不适合作为正式实验条件。

直接运行：

```bash
./run.sh
```

也可以明确调用 Python：

```bash
python run_live_fusion.py
```

在这台电脑上，`run.sh` 会自动找到现有的 `foundation-raft` 环境，因此即使当前终端忘记执行
`conda activate` 也能运行。换电脑后可以明确指定 Python：

```bash
PYTHON_BIN=/path/to/conda/env/bin/python ./run.sh
```

程序默认执行以下操作：

- 关闭 Gemini 红外散斑投射器：`--emitter off`。
- 使用 RAFT-Stereo 生成每帧深度。
- 用 ICP 估计当前相机坐标系到上一帧坐标系的变换。
- 每 3 个成功跟踪帧融合一次，地图以 1 cm 体素降采样。
- Open3D 窗口实时显示融合点云，不创建新的结果目录。

鼠标左键旋转、滚轮缩放、右键平移。关闭 Open3D 窗口即可停止相机。扫描时要缓慢、连续移动，
保证相邻帧运动小于默认的 `10 cm / 10°`；过快运动会显示 `icp=REJECT`，该帧不会污染地图。

限制运行 300 帧但仍不保存：

```bash
./run.sh --frames 300
```

无窗口诊断（仍然不保存）：

```bash
./run.sh --no-window --frames 300
```

常用参数：

- `--min-depth 0.15`：保留的最近深度，单位米。
- `--max-depth 3.0`：保留的最远深度，单位米。
- `--point-stride 2`：点云每隔 2 个像素采样一次；改为 1 得到最密点云。
- `--fusion-every 3`：每 3 个成功跟踪帧融合一次。
- `--map-voxel 0.01`：融合地图的体素大小，单位米。
- `--max-map-points 1000000`：内存地图点数上限。
- `--iterations 7`：RAFT 更新次数；保持 7 才与实验报告一致。
- `--emitter on/off/unchanged`：开启、关闭或不修改红外投射器。

关闭散斑会使无纹理区域更难匹配。本机诊断中，有效深度比例从开启散斑时约 60% 降至关闭后的
约 48%。如果场景本身纹理很少、融合质量明显下降，可用 `./run.sh --emitter on` 做对照。

当前融合是相邻帧 ICP + 体素地图，不包含 IMU、回环检测和全局图优化。长距离移动后可能累计
漂移，因此它适合第一阶段的小范围物体/桌面扫描，不能等同于完整 SLAM。

## 5. 可选：保存单帧结果

实时融合默认不保存。需要保留原始图、深度和单帧 PLY 做定量实验时，使用原来的保存入口：

```bash
python run_camera.py \
  --frames 300 \
  --save-every 30 \
  --output outputs/known_plane_0500mm
```

该模式现在也默认关闭散斑；需要开启时添加 `--emitter on`。每个保存目录包含：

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
