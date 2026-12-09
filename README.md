# Open3D 深度相机点云配准 + 外参标定 Demo

这个 demo 用两帧深度/RGB 图像完成一条可验证的闭环：

1. 将深度图按相机内参反投影为彩色点云；
2. 体素降采样、去除离群点并估计法向量；
3. 用 FPFH + RANSAC 做粗配准，再用点到平面 ICP 精配准；
4. 输出相机 A 到相机 B 的 4×4 外参矩阵、重叠率、RMSE 和合成数据真值误差；
5. 保存 PLY 点云、前后对比图、JSON 标定结果和可复跑的两帧数据。

> “标定”在本 demo 中特指 **相机 A → 相机 B 的外参标定**。机器人手眼标定还需要机器人法兰/末端位姿与相机检测位姿的多组对应，不能仅凭两帧点云完成。

## 已在当前电脑验证

- Python 3.12.16
- Open3D 0.19.0
- CPU 即可，不要求 CUDA
- 验证命令：`.\run_demo.ps1`

## 一、先跑无需相机的完整 demo

在项目目录打开 PowerShell：

```powershell
.\run_demo.ps1
```

若首次在新电脑运行：

```powershell
.\setup_demo.ps1
.\run_demo.ps1
```

必须使用 **64 位 Python 3.12**。若 `py`/`python` 不在 PATH 中，从
<https://www.python.org/downloads/windows/> 安装 Python 3.12，并勾选
“Add python.exe to PATH”。

如果你在中国大陆，默认 PyPI 下载 Open3D 很慢，可改用镜像：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

运行后检查：

| 文件 | 用途 |
| --- | --- |
| `outputs/registration_before_after.png` | 左：配准前；右：配准后。红色为源点云，青色为目标点云 |
| `outputs/registration_result.ply` | 可在 Open3D、CloudCompare 或 MeshLab 中打开的三维结果 |
| `outputs/calibration.json` | 最终 `T_target_source` 外参和精度摘要 |
| `outputs/report.json` | 点数、fitness、RMSE、真值误差、运行环境结果 |
| `outputs/input_color_depth.png` | 两帧彩色图和深度图诊断面板 |
| `outputs/frame_a.npz`, `outputs/frame_b.npz` | 可再次输入的 RGB-D 样例 |

需要直接弹出 Open3D 三维窗口时：

```powershell
.\run_demo.ps1 -Interactive
```

## 二、换成真实相机采集

### Intel RealSense（D435i、D455、L515 等）

1. 安装 Intel RealSense SDK 2.0，并先用 RealSense Viewer 确认彩色流、深度流都能出图。
2. 安装 Python 相机驱动：

```powershell
.\.venv\Scripts\python.exe -m pip install pyrealsense2
```

3. 连接相机并采集两帧：

```powershell
.\.venv\Scripts\python.exe .\capture_realsense.py --output .\data
```

脚本会提示你先拍摄 A，再平移/小幅转动相机拍摄 B。两次画面必须有 **50% 以上重叠**，距离建议 0.5–1.5 m。

4. 运行真实数据配准/标定：

```powershell
.\.venv\Scripts\python.exe .\open3d_calibration_demo.py --mode npz --source .\data\frame_a.npz --target .\data\frame_b.npz --output .\outputs\real
```

如果 `pyrealsense2` 没有适配你的 Python 版本，请单独建立 Python 3.11 环境；Open3D 与 RealSense 驱动可以安装在同一环境中。

### 其他深度相机

将两帧保存为 `.npz`，每帧必须包含：

```text
color        H×W×3 uint8，RGB 顺序
depth        H×W，uint16 或 float
depth_scale  深度原始值转米的除数；单位 mm 的 uint16 通常填 1000
fx, fy, cx, cy  彩色相机内参
width, height   可选，默认从图像尺寸读取
```

原则是：深度图和彩色图必须已经像素对齐，并且深度值与内参属于同一种图像坐标系。

## 三、结果怎么判断

- `refined_fitness`：目标点云中落在 ICP 距离阈值内的比例。真实场景建议大于 0.35；目标几何越完整越高。
- `refined_rmse_m`：内点均方根误差。理想桌面场景通常约 2–8 mm；超过 15 mm 应检查深度噪声和对齐。
- `translation_error_mm` / `rotation_error_deg`：只在合成模式存在，是本 demo 的真值误差，不是真实相机指标。
- `T_target_source`：用列向量时采用 `p_target = T_target_source @ p_source`。

真实数据没有真值，不能把 `fitness` 当成准确度。工程验收应额外使用标定板、三组以上已知点或测量设备。

## 四、常见失败原因

1. 两帧中心重叠不足：只拍到桌面或不同物体，RANSAC 会得到错误外参。
2. 彩色与深度未对齐：点云能看到彩色重影，需启用相机 SDK 的 align 功能。
3. 内参填错：平面会弯曲或整体尺度不正确。
4. 场景过于对称：纯平板、圆柱或单一面墙无法唯一确定位姿，应增加不对称箱体/标定板。
5. 深度噪声和离群点过大：先用 RealSense Viewer/CloudCompare 检查原始深度，再调整 `--voxel-size`。
6. 大视角变化：当前默认 FPFH+RANSAC 可处理中等重叠；若两组点云几乎不重叠，需要先使用标记点或多视角连续重建。

## 五、文件说明

- `open3d_calibration_demo.py`：合成数据、NPZ 输入、配准、标定和报告主程序。
- `capture_realsense.py`：RealSense 两帧采集脚本。
- `run_demo.ps1`：一条命令运行合成闭环。
- `setup_demo.ps1`：创建虚拟环境并安装全部必需依赖。
- `requirements.txt`：Open3D 依赖。

## 六、机器人手眼标定需要补充什么

如果目标是为机械臂做 `T_base_camera`，除了本 demo 还需要：

- 机器人品牌与通信方式（例如 UR RTDE、FANUC、ABB、越疆、遨博）；
- 多组同步记录：`T_base_flange` 与相机中的标定板位姿 `T_camera_board`；
- 标定板实际尺寸和坐标系定义；
- 确认目标是“眼在手上”（相机装末端）还是“眼在手外”（相机固定）。

至少采集 8–15 个差异明显的机器人姿态，再做手眼求解 `AX=XB`。目前的 A→B 点云外参可以作为其中“相机检测标定板位姿”的基础步骤。
