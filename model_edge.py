import torch
from torch import nn
from OpticalLayers import DiffLayer, Diffraction, pass_len


class PI_DNN(nn.Module):
    def __init__(
        self,
        M,
        L,
        lambda0,
        z_list,
        f_len,
        phase_init_scale=0.01,
        use_amplitude=True,
        amp_init=0.95,
    ):
        super().__init__()

        # Input -> Lens
        self.prop_d1 = Diffraction(M, L, lambda0, z_list[0])

        # Lens + propagation to quasi-Fourier plane
        self.lens_layer = pass_len(M, L, lambda0, z_list[1], f_len)

        # Two trainable diffractive layers
        self.diff_layer1 = DiffLayer(
            M,
            L,
            lambda0,
            z_list[2],
            phase_init_scale=phase_init_scale,
            use_amplitude=use_amplitude,
            amp_init=amp_init,
        )
        self.diff_layer2 = DiffLayer(
            M,
            L,
            lambda0,
            z_list[3],
            phase_init_scale=phase_init_scale,
            use_amplitude=False,
            amp_init=amp_init,
        )

    def forward(self, u0, L):
        u1 = self.prop_d1(u0)
        u2 = self.lens_layer(u1, L)
        u3 = self.diff_layer1(u2)
        u4 = self.diff_layer2(u3)
        return u4
