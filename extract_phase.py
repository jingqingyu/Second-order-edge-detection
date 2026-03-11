import torch
import numpy as np
import scipy.io as sio
import cv2

def extract_and_save_phase(model_path="edge_net_2_amp_on.pt", mat_save_path="diff_phases.mat"):
    print(f"正在加载模型权重: {model_path} ...")
    # 加载模型权重（映射到 CPU，防止没有 GPU 的环境报错）
    state_dict = torch.load(model_path, map_location="cpu")
    
    # 提取第一层和第二层的相位参数
    # squeeze() 用于去掉 batch 和 channel 维度，使其变成 2D 矩阵 (420, 420)
    phase1_raw = state_dict["diff_layer1.params"].squeeze().numpy()
    phase2_raw = state_dict["diff_layer2.params"].squeeze().numpy()
    
    # 在光学中，相位是 2π 周期的，因此将其折叠（取模）到 [0, 2π] 之间
    phase1_wrapped = np.mod(phase1_raw, 2 * np.pi)
    phase2_wrapped = np.mod(phase2_raw, 2 * np.pi)
    
    # ==========================================
    # 1. 保存为 MATLAB 可读的 .mat 文件
    # ==========================================
    sio.savemat(mat_save_path, {
        'phase_layer1': phase1_wrapped,
        'phase_layer2': phase2_wrapped
    })
    print(f"成功保存 MATLAB 格式数据 -> {mat_save_path}")
    
    # ==========================================
    # 2. 保存为 8-bit BMP 图像 (常用于直接导入 SLM)
    # 映射关系: 0 -> 0, 2π -> 255
    # ==========================================
    phase1_bmp = ((phase1_wrapped / (2 * np.pi)) * 255).astype(np.uint8)
    phase2_bmp = ((phase2_wrapped / (2 * np.pi)) * 255).astype(np.uint8)
    
    cv2.imwrite("layer1_phase.bmp", phase1_bmp)
    cv2.imwrite("layer2_phase.bmp", phase2_bmp)
    print("成功保存 SLM 可用的 BMP 图像 -> layer1_phase.bmp, layer2_phase.bmp")

if __name__ == "__main__":
    extract_and_save_phase()
    # 调用函数
    extract_and_save_phase(model_path="edge_net_2_amp_on.pt")