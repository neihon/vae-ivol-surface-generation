import torch
import torch.nn as nn

# NOTE: surfaces_dataset.npy
# input:  z (batch, latent_dim)  — sampled latent vector
# output: (batch, 105) — reconstructed flattened surface
# reshaped to (batch, 15, 7) by VAE.forward()

# latent_dim -> 128 -> 256 -> 105
# NOTE: leave no final activation
# output z-score normalised, not bounded to [-1, 1]

#NOTE: Base VAE
class Decoder(nn.Module):
    def __init__(self, opt):
        super().__init__()

        latent_dim = opt.latent_dim
        
        # 15 * 7 = 105
        output_dim = opt.n_strikes * opt.n_expiries

        self.main = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
        )

    # z: (batch, latent_dim)
    # returns: (batch, 105) flattened reconstructed surface
    def forward(self, z):
        return self.main(z)