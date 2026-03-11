# PI-DNN 二阶边缘检测项目

本项目实现了一个基于衍射光学传播的 PI-DNN（光电融合/光学启发神经网络）二阶边缘检测流程，包含：
- PyTorch 训练与测试
- 相位/振幅参数导出
- MATLAB 可视化与光学仿真验证

## 1. 项目概览

模型的光学前向链路如下：
1. 自由空间传播 `d1`
2. 透镜相位调制 + 传播 `d2`
3. 衍射层 1 + 传播 `d3`
4. 衍射层 2 + 传播 `d4`
5. 传感器读出光强 `I = |u|^2`

当前默认物理参数（训练/测试一致）：
- `M = 420`
- `L = 5.25e-3 m`
- `lambda0 = 632.8e-9 m`
- `f_len = 0.4 m`
- `z_list = [0.1, 0.4, 0.2, 0.2] m`

## 2. 文件说明

- `OpticalLayers.py`：光学层实现（自由传播、透镜传播、可训练衍射层）
- `model_edge.py`：PI-DNN 网络结构
- `train_edge_2.py`：训练脚本
- `test_edge_2.py`：单图测试与可视化脚本
- `extract_phase.py`：从权重导出相位图
- `matlab_phase_edge_demo.m`：MATLAB 相位+振幅仿真验证脚本
- `phase_2.m`：简化版相位可视化脚本

## 3. 环境依赖

建议：
- Python 3.10+
- PyTorch（可选 CUDA）

安装依赖：

```bash
pip install torch torchvision numpy opencv-python matplotlib scipy
```

训练时会自动下载 MNIST 到 `./data`。

## 4. 快速开始

### 4.1 训练

```bash
python train_edge_2.py --epochs 40 --batch-size 8 --lr 1e-4 --laplace-ksize 5 --gauss-ksize 15 --gauss-sigma 3.0 --edge-threshold 0.2 --quantile-norm 0.99 --phase-init-scale 0.01 --amp-init 0.95 --save-path edge_net_2_amp_default_on.pt --use-amplitude
```

### 4.2 测试（单图）

```bash
python test_edge_2.py --image 0006.png --model edge_net_2_amp_default_on.pt --input-size 256 --laplace-ksize 5 --gauss-ksize 15 --gauss-sigma 3.0 --quantile-norm 0.99 --display-threshold 0.35 --phase-init-scale 0.01 --amp-init 0.95 --use-amplitude
```

测试会显示：
- 输入图
- 二阶 GT
- 模型输出
- 全物理场（420x420）

## 5. 导出到 MATLAB

### 5.1 仅导出相位

```bash
python extract_phase.py
```

输出：
- `diff_phases.mat`
- `layer1_phase.bmp`
- `layer2_phase.bmp`

### 5.2 导出相位 + 振幅（推荐）

```bash
python -c "import torch, numpy as np, scipy.io as sio; m='edge_net_2_amp_default_on.pt'; s=torch.load(m,map_location='cpu'); p1=np.mod(s['diff_layer1.params'].squeeze().numpy(),2*np.pi); p2=np.mod(s['diff_layer2.params'].squeeze().numpy(),2*np.pi); a1=torch.sigmoid(s['diff_layer1.amp']).squeeze().numpy() if 'diff_layer1.amp' in s else np.ones_like(p1); sio.savemat('diff_phase_amp.mat', {'phase_layer1':p1,'phase_layer2':p2,'amp_layer1':a1}); print('saved diff_phase_amp.mat from', m)"
```

## 6. MATLAB 验证

在 MATLAB 里运行：

```matlab
projectDir = fileparts(mfilename('fullpath'));
cd(projectDir);
matlab_phase_edge_demo
```

`matlab_phase_edge_demo.m` 会：
- 加载 `phase_layer1 / phase_layer2 / amp_layer1`
- 按与 Python 一致的光学链路做传播
- 使用与 OpenCV `Laplacian(ksize=5)` 对齐的方式构建 GT
- 输出相关性与 MSE

## 7. 当前实现说明

- `diff_layer1` 可启用振幅+相位调制（主要负责高通能力）
- `diff_layer2` 当前在 `model_edge.py` 中固定为纯相位调制
- 训练标签使用二阶响应：`Laplacian -> 平方 -> 分位数归一化`

## 8. 已知局限

- FFT 传播本质是循环卷积，边界回卷会带来干扰
- GT 为算法标签，不是实验测得光学真值，存在域间差异
- 若训练启用振幅但 MATLAB 只加载相位，结果会明显偏差

