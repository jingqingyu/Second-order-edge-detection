import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model_edge import PI_DNN


def get_second_order_edges(
    images_tensor: torch.Tensor,
    laplace_ksize: int = 5,
    gauss_ksize: int = 15,
    gauss_sigma: float = 3.0,
) -> torch.Tensor:
    """Generate second-order targets with Gaussian-smoothed Laplacian magnitude."""
    imgs_np = images_tensor.detach().cpu().numpy()
    edges = []
    for img in imgs_np:
        img_f32 = np.clip(img, 0.0, 1.0).astype(np.float32)
        blur = cv2.GaussianBlur(img_f32, (gauss_ksize, gauss_ksize), sigmaX=gauss_sigma, sigmaY=gauss_sigma)
        lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=laplace_ksize)

        edge = lap ** 2
        p = np.percentile(edge, 99.0)
        edge = edge / (p + 1e-8)
        edge = np.clip(edge, 0.0, 1.0)
        edges.append(edge.astype(np.float32))

    return torch.from_numpy(np.stack(edges, axis=0)).to(images_tensor.device)


def robust_normalize(intensity: torch.Tensor, q: float = 0.99, min_scale: float = 1e-3) -> torch.Tensor:
    b = intensity.size(0)
    flat = intensity.view(b, -1)
    scale = torch.quantile(flat, q, dim=1, keepdim=True).detach()
    scale = torch.clamp(scale, min=min_scale)
    pred = intensity / scale.view(-1, 1, 1)
    return torch.clamp(pred, 0.0, 1.0)


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window: int = 11) -> torch.Tensor:
    """Differentiable SSIM loss for [B, H, W] tensors in [0, 1]."""
    x = pred.unsqueeze(1)
    y = target.unsqueeze(1)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window // 2

    mu_x = F.avg_pool2d(x, kernel_size=window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, kernel_size=window, stride=1, padding=pad)

    sigma_x = F.avg_pool2d(x * x, kernel_size=window, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, kernel_size=window, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, kernel_size=window, stride=1, padding=pad) - mu_x * mu_y

    ssim_num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    ssim_den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    ssim_map = ssim_num / (ssim_den + 1e-8)
    return torch.clamp((1.0 - ssim_map) * 0.5, 0.0, 1.0).mean()


def train_edge_2(
    epochs: int = 30,
    batch_size: int = 8,
    lr: float = 1e-4,
    save_path: str = "edge_net_2.pt",
    subset_size: int = 0,
    laplace_ksize: int = 5,
    gauss_ksize: int = 15,
    gauss_sigma: float = 3.0,
    edge_threshold: float = 0.2,
    quantile_norm: float = 0.99,
    phase_init_scale: float = 0.01,
    use_amplitude: bool = False,
    amp_init: float = 0.95,
):
    # Optical/physical parameters (must match test script)
    M = 420
    L = 5.25e-3
    lambda0 = 632.8e-9
    f_len = 0.4
    z_list = [0.1, 0.4, 0.2, 0.2]

    input_size = 256
    pad = (M - input_size) // 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
    ])

    ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    if subset_size > 0:
        subset_size = min(subset_size, len(ds))
        ds = torch.utils.data.Subset(ds, range(subset_size))
        print(f"Using subset: {subset_size} samples")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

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

    # === 在创建 optimizer 前插入（替换原来的 optimizer 和 scheduler）===
    # phase 和 amp 参数分组优化：phase 更小 lr，amp 更大 lr
    phase_params = []
    amp_params = []
    for name, p in model.named_parameters():
        if 'params' in name.lower():          # DiffLayer 的 phase 参数
            phase_params.append(p)
        elif 'amp' in name.lower():           # DiffLayer 的 amplitude 参数
            amp_params.append(p)

    param_groups = [{'params': phase_params, 'lr': 1e-4, 'weight_decay': 1e-5}]
    if len(amp_params) > 0:
        param_groups.append({'params': amp_params, 'lr': 1e-3, 'weight_decay': 1e-5})

    optimizer = optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    loss_mse = torch.nn.MSELoss()
    loss_bce = torch.nn.BCELoss()

    # === 初始 loss 检查（必须看到 ~0.43~0.45 才正常）===
    print("=== Initial loss check ===")
    model.eval()
    with torch.no_grad():
        imgs, _ = next(iter(loader))
        imgs = imgs.squeeze(1).to(device)
        imgs = (imgs > 0.5).float()
        target_edges = get_second_order_edges(imgs, laplace_ksize=laplace_ksize, gauss_ksize=gauss_ksize, gauss_sigma=gauss_sigma)
        input_pad = F.pad(imgs, (pad, pad, pad, pad), mode="constant", value=0)
        outputs = model(input_pad, L)
        outputs_unpad = outputs[:, pad:-pad, pad:-pad]
        intensity = torch.abs(outputs_unpad) ** 2
        intensity = torch.flip(intensity, dims=[1, 2])
        pred = robust_normalize(intensity, q=quantile_norm, min_scale=1e-3)
        mse = loss_mse(pred, target_edges)
        bce = loss_bce(pred, target_edges)
        ssim = ssim_loss(pred, target_edges)
        init_loss = 0.35 * mse + 0.25 * bce + 0.40 * ssim
        print(f"Initial loss: {init_loss.item():.6f} (mse={mse.item():.4f}, bce={bce.item():.4f}, ssim={ssim.item():.4f})")
    model.train()

    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for step, (imgs, _) in enumerate(loader, start=1):
            imgs = imgs.squeeze(1).to(device)
            imgs = (imgs > 0.5).float()

            target_edges = get_second_order_edges(
                imgs,
                laplace_ksize=laplace_ksize,
                gauss_ksize=gauss_ksize,
                gauss_sigma=gauss_sigma,
            )

            input_pad = F.pad(imgs, (pad, pad, pad, pad), mode="constant", value=0)
            outputs = model(input_pad, L)

            outputs_unpad = outputs[:, pad:-pad, pad:-pad]
            intensity = torch.abs(outputs_unpad) ** 2
            intensity = torch.flip(intensity, dims=[1, 2])
            pred = robust_normalize(intensity, q=quantile_norm, min_scale=1e-3)

            mse = loss_mse(pred, target_edges)
            bce = loss_bce(pred, target_edges)
            ssim = ssim_loss(pred, target_edges)
            loss = 0.35 * mse + 0.25 * bce + 0.40 * ssim

            # === 在 loss 计算后（optimizer.zero_grad() 之前）插入正则项 ===
            reg_loss = 0.0
            for layer in [model.diff_layer1, model.diff_layer2]:
                if hasattr(layer, 'params'):
                    reg_loss += torch.mean(layer.params ** 2)
            loss = 0.35 * mse + 0.25 * bce + 0.40 * ssim + 1e-5 * reg_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            epoch_loss += loss.item()

            if step % 50 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] Step [{step}/{len(loader)}] "
                    f"Loss: {loss.item():.6f} (mse={mse.item():.4f}, bce={bce.item():.4f}, ssim={ssim.item():.4f})"
                )

        scheduler.step()
        avg_loss = epoch_loss / max(len(loader), 1)
        print(f"Epoch [{epoch + 1}/{epochs}] Avg Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model -> {save_path} (loss={best_loss:.6f})")

    print("Training completed.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train PI-DNN for second-order edge detection")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save-path", type=str, default="edge_net_2.pt")
    parser.add_argument("--subset-size", type=int, default=0, help="0 means full dataset")

    parser.add_argument("--laplace-ksize", type=int, default=5, choices=[1, 3, 5, 7], help="Laplacian kernel size")
    parser.add_argument("--gauss-ksize", type=int, default=15, choices=[3, 5, 7, 9, 11, 13, 15], help="Gaussian kernel size")
    parser.add_argument("--gauss-sigma", type=float, default=3.0, help="Gaussian sigma before Laplacian")
    parser.add_argument("--edge-threshold", type=float, default=0.2, help="Threshold for edge BCE target")
    parser.add_argument("--quantile-norm", type=float, default=0.99, help="Quantile used for robust normalization")

    parser.add_argument("--phase-init-scale", type=float, default=0.01, help="Init scale of phase raw params")
    parser.add_argument("--amp-init", type=float, default=0.95, help="Initial amplitude transmission")
    parser.add_argument("--use-amplitude", dest="use_amplitude", action="store_true")
    parser.add_argument("--no-amplitude", dest="use_amplitude", action="store_false")
    parser.set_defaults(use_amplitude=True)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_edge_2(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=args.save_path,
        subset_size=args.subset_size,
        laplace_ksize=args.laplace_ksize,
        gauss_ksize=args.gauss_ksize,
        gauss_sigma=args.gauss_sigma,
        edge_threshold=args.edge_threshold,
        quantile_norm=args.quantile_norm,
        phase_init_scale=args.phase_init_scale,
        use_amplitude=args.use_amplitude,
        amp_init=args.amp_init,
    )
