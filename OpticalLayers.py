# -*- coding: utf-8 -*-
"""
Core optical layers for PI-DNN.
"""

import torch
from torch import nn
from torch.fft import fft2, fftshift, ifft2, ifftshift

PI = torch.pi


class DiffLayer(nn.Module):
    """Trainable diffraction layer with learnable amplitude and phase modulation."""

    def __init__(
        self,
        M,
        L,
        lambda0,
        z,
        phase_init_scale=0.01,
        use_amplitude=True,
        amp_init=0.95,
    ):
        super().__init__()
        # Zero init: most stable start (transparent phase, no initial phase distortion).
        self.params = nn.Parameter(torch.zeros(1, M, M))

        self.use_amplitude = use_amplitude
        if use_amplitude:
            # High-pass-inspired initialization: T = r^2, where r is normalized radial distance in [0, 1].
            coords = torch.linspace(-1.0, 1.0, M)
            yy, xx = torch.meshgrid(coords, coords, indexing="ij")
            r = torch.sqrt(xx ** 2 + yy ** 2) / torch.sqrt(torch.tensor(2.0))
            r = torch.clamp(r, 0.0, 1.0)
            T = r ** 2
            T = torch.clamp(T, 1e-6, 1.0 - 1e-6)
            logit = torch.log(T / (1.0 - T + 1e-8))
            self.amp = nn.Parameter(logit.unsqueeze(0))
        else:
            # Phase-only mode: fixed transmission.
            self.register_buffer("fixed_transmission", torch.full((1, M, M), amp_init))

        self.register_buffer("H", self.get_kernel(M, L, lambda0, z))

    def forward(self, u1):
        phase_mod = torch.exp(1j * self.params)
        if self.use_amplitude:
            amp_mod = torch.sigmoid(self.amp)
        else:
            amp_mod = self.fixed_transmission
        u_mod = u1 * amp_mod * phase_mod
        U1 = fft2(fftshift(u_mod))
        U2 = U1 * self.H
        return ifftshift(ifft2(U2))

    def get_kernel(self, M, L, lambda0, z):
        dx = L / M
        k = 2 * PI / lambda0
        fx = torch.linspace(-1 / (2 * dx), 1 / (2 * dx) - 1 / L, M)
        FX, FY = torch.meshgrid(fx, fx, indexing="ij")

        A = 1 - ((lambda0 * FX) ** 2 + (lambda0 * FY) ** 2)
        A = A + 0j
        H = torch.exp(1j * k * z * torch.sqrt(A))
        H = fftshift(H)
        return H.unsqueeze(0)

    def phase_init(self, phase):
        with torch.no_grad():
            phase_data = phase.data if isinstance(phase, torch.nn.Parameter) else phase
            self.params.copy_(phase_data)


class Diffraction(nn.Module):
    """Free-space diffraction layer."""

    def __init__(self, M, L, lambda0, z):
        super().__init__()
        self.register_buffer("H", self.get_kernel(M, L, lambda0, z))
        X, Y = self.get_gridXY(M, L)
        self.register_buffer("X", X)
        self.register_buffer("Y", Y)
        self.L = L

    def forward(self, u1):
        U1 = fft2(fftshift(u1))
        U2 = U1 * self.H
        return ifftshift(ifft2(U2))

    def get_kernel(self, M, L, lambda0, z):
        dx = L / M
        k = 2 * PI / lambda0
        fx = torch.linspace(-1 / (2 * dx), 1 / (2 * dx) - 1 / L, M)
        FX, FY = torch.meshgrid(fx, fx, indexing="ij")

        A = 1 - ((lambda0 * FX) ** 2 + (lambda0 * FY) ** 2)
        A = A + 0j
        H = torch.exp(1j * k * z * torch.sqrt(A))
        H = fftshift(H)
        return H.unsqueeze(0)

    def get_gridXY(self, M, L):
        dx = L / M
        x = torch.linspace(-L / 2, L / 2 - dx, M)
        X, Y = torch.meshgrid(x, x, indexing="ij")
        return X, Y


class pass_len(nn.Module):
    """Lens phase modulation + propagation."""

    def __init__(self, M, L, lambda0, z, f_len):
        super().__init__()
        self.register_buffer("H", self.get_kernel(M, L, lambda0, z))
        X, Y = self.get_gridXY(M, L)
        self.register_buffer("X", X)
        self.register_buffer("Y", Y)
        self.L = L
        self.f_len = f_len
        self.lambda0 = lambda0

    def forward(self, u1, L):
        _ = L  # keep signature for compatibility
        r = torch.sqrt(self.X ** 2 + self.Y ** 2)
        mask = (r <= (self.L / 2)).to(self.X.dtype)

        k = 2 * PI / self.lambda0
        lens_phase = -k * (self.X ** 2 + self.Y ** 2) / (2 * self.f_len)
        u2 = u1 * torch.exp(1j * lens_phase) * mask

        U1 = fft2(fftshift(u2))
        U2 = U1 * self.H
        return ifftshift(ifft2(U2))

    def get_kernel(self, M, L, lambda0, z):
        dx = L / M
        k = 2 * PI / lambda0
        fx = torch.linspace(-1 / (2 * dx), 1 / (2 * dx) - 1 / L, M)
        FX, FY = torch.meshgrid(fx, fx, indexing="ij")

        A = 1 - ((lambda0 * FX) ** 2 + (lambda0 * FY) ** 2)
        A = A + 0j
        H = torch.exp(1j * k * z * torch.sqrt(A))
        H = fftshift(H)
        return H.unsqueeze(0)

    def get_gridXY(self, M, L):
        dx = L / M
        x = torch.linspace(-L / 2, L / 2 - dx, M)
        X, Y = torch.meshgrid(x, x, indexing="ij")
        return X, Y


class ATF_psf(nn.Module):
    def __init__(self, M):
        super().__init__()
        self.params = nn.Parameter(torch.rand(M, M))

    def forward(self, u1):
        phase_data = torch.remainder(self.params, 2 * PI)
        atf = u1 * torch.exp(1j * phase_data)
        return atf.to(self.params.device)

    def phase_init(self, phase):
        with torch.no_grad():
            if isinstance(phase, torch.nn.Parameter):
                self.params.copy_(phase.data)
            else:
                self.params.copy_(phase)
