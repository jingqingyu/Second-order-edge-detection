import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.io import ImageReadMode, read_image

from model_edge import PI_DNN


def get_second_order_edge_single(
    img_tensor_2d: torch.Tensor,
    laplace_ksize: int = 5,
    gauss_ksize: int = 15,
    gauss_sigma: float = 3.0,
) -> np.ndarray:
    img_np = np.clip(img_tensor_2d.detach().cpu().numpy(), 0.0, 1.0).astype(np.float32)
    blur = cv2.GaussianBlur(img_np, (gauss_ksize, gauss_ksize), sigmaX=gauss_sigma, sigmaY=gauss_sigma)
    lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=laplace_ksize)
    edge = lap ** 2
    p = np.percentile(edge, 99.0)
    edge = edge / (p + 1e-8)
    edge = np.clip(edge, 0.0, 1.0)
    return edge


def robust_normalize_single(img: torch.Tensor, q: float = 0.99, min_scale: float = 1e-3) -> torch.Tensor:
    flat = img.reshape(-1)
    scale = torch.quantile(flat, q)
    scale = torch.clamp(scale, min=min_scale)
    out = img / scale
    return torch.clamp(out, 0.0, 1.0)


def enhance_prediction(pred: np.ndarray, threshold: float = 0.35) -> np.ndarray:
    pred = np.clip(pred, 0.0, 1.0)
    blur = cv2.GaussianBlur(pred, (5, 5), sigmaX=1.0)
    unsharp = np.clip(pred + 1.2 * (pred - blur), 0.0, 1.0)
    enhanced = np.clip((unsharp - threshold) / (1.0 - threshold + 1e-8), 0.0, 1.0)
    return enhanced


def run_inference(
    image_path: str,
    model_path: str,
    input_size: int = 256,
    threshold: float = 0.5,
    laplace_ksize: int = 5,
    gauss_ksize: int = 15,
    gauss_sigma: float = 3.0,
    display_threshold: float = 0.35,
    quantile_norm: float = 0.99,
    phase_init_scale: float = 0.01,
    use_amplitude: bool = True,
    amp_init: float = 0.95,
):
    # Optical/physical parameters (must match training)
    M = 420
    L = 5.25e-3
    lambda0 = 632.8e-9
    f_len = 0.4
    z_list = [0.1, 0.4, 0.2, 0.2]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PI_DNN(
        M=M,
        L=L,
        lambda0=lambda0,
        z_list=z_list,
        f_len=f_len,
        phase_init_scale=phase_init_scale,
        use_amplitude=use_amplitude,
        amp_init=amp_init,
    ).to(device)

    state = torch.load(model_path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[Warn] Missing keys: {missing}")
    if unexpected:
        print(f"[Warn] Unexpected keys: {unexpected}")
    model.eval()

    img_raw = read_image(image_path, mode=ImageReadMode.GRAY).float() / 255.0
    transform = transforms.Resize((input_size, input_size))
    img_tensor = transform(img_raw).to(device)
    img_tensor = (img_tensor > threshold).float()

    second_order_gt = get_second_order_edge_single(
        img_tensor.squeeze(0),
        laplace_ksize=laplace_ksize,
        gauss_ksize=gauss_ksize,
        gauss_sigma=gauss_sigma,
    )

    pad = (M - input_size) // 2
    if pad < 0:
        raise ValueError(f"input_size={input_size} exceeds model grid M={M}")

    with torch.no_grad():
        input_pad = F.pad(img_tensor, (pad, pad, pad, pad), mode="constant", value=0)
        output_field = model(input_pad, L)

        output_crop = output_field[..., pad:-pad, pad:-pad] if pad > 0 else output_field
        intensity = torch.abs(output_crop) ** 2
        intensity = torch.flip(intensity, dims=[1, 2]).squeeze(0)
        pred_vis = robust_normalize_single(intensity, q=quantile_norm).cpu().numpy()
        pred_vis_enhanced = enhance_prediction(pred_vis, threshold=display_threshold)

        full_intensity = torch.abs(output_field) ** 2
        full_intensity = torch.flip(full_intensity, dims=[1, 2]).squeeze(0)
        center = full_intensity[pad:-pad, pad:-pad] if pad > 0 else full_intensity
        center_scale = torch.clamp(torch.quantile(center.reshape(-1), quantile_norm), min=1e-3)
        full_vis = torch.clamp(full_intensity / center_scale, 0.0, 1.0).cpu().numpy()

    plt.figure(figsize=(12, 4), dpi=150)

    plt.subplot(1, 4, 1)
    plt.title(f"Input ({input_size}x{input_size})")
    plt.imshow(img_tensor.squeeze().cpu(), cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Laplacian GT")
    plt.imshow(second_order_gt, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Model Output (Enhanced)")
    plt.imshow(pred_vis_enhanced, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Full Field (420x420)")
    plt.imshow(full_vis, cmap="gray")
    plt.plot([0, 419, 419, 0, 0], [0, 0, 419, 419, 0], "r--", linewidth=1)
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description="Test PI-DNN second-order (Laplacian) edge detector")
    parser.add_argument("--image", type=str, default="0006.png", help="input image path")
    parser.add_argument("--model", type=str, default="edge_net_2.pt", help="trained model path")
    parser.add_argument("--input-size", type=int, default=256, help="resized input size (<=420)")
    parser.add_argument("--threshold", type=float, default=0.5, help="binarization threshold")

    parser.add_argument("--laplace-ksize", type=int, default=5, choices=[1, 3, 5, 7], help="Laplacian kernel size")
    parser.add_argument("--gauss-ksize", type=int, default=15, choices=[3, 5, 7, 9, 11, 13, 15], help="Gaussian kernel size")
    parser.add_argument("--gauss-sigma", type=float, default=3.0, help="Gaussian sigma before Laplacian")
    parser.add_argument("--display-threshold", type=float, default=0.35, help="Display threshold for sharper edges")
    parser.add_argument("--quantile-norm", type=float, default=0.99, help="Quantile used for output normalization")

    parser.add_argument("--phase-init-scale", type=float, default=0.01)
    parser.add_argument("--amp-init", type=float, default=0.95)
    parser.add_argument("--use-amplitude", dest="use_amplitude", action="store_true")
    parser.add_argument("--no-amplitude", dest="use_amplitude", action="store_false")
    parser.set_defaults(use_amplitude=True)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(
        image_path=args.image,
        model_path=args.model,
        input_size=args.input_size,
        threshold=args.threshold,
        laplace_ksize=args.laplace_ksize,
        gauss_ksize=args.gauss_ksize,
        gauss_sigma=args.gauss_sigma,
        display_threshold=args.display_threshold,
        quantile_norm=args.quantile_norm,
        phase_init_scale=args.phase_init_scale,
        use_amplitude=args.use_amplitude,
        amp_init=args.amp_init,
    )
