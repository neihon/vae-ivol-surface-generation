import torch
import torch.nn as nn

from encoder import VariationalEncoder
from decoder import Decoder

# Input:  (batch, 105)
#         normalised flattened surface (15 moneyness x 7 expiry)
#         surface tensor per day: shape (n_strikes, n_expiries)
#         n_strikes: ~10-15 moneyness buckets (0.85 to 1.15 K/F)
#         n_expiries: ~6-8 standard expiries (7d, 14d, 30d, 60d, 90d, 180d, 365d)

# Output: (batch, 15, 7)
#         reconstructed surface

# Loss = reconstruction MSE (NOTE: on observed IV points only)
#      + beta (anneal from 0 to 1 over first N epochs)
#      * KL divergence 
#      + lambda
#      * arbitrage penalty (soft penalty for calendar spread violations)

class VariationalAutoencoder(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.encoder = VariationalEncoder(opt)
        self.decoder = Decoder(opt)

    # x:    (batch, 105)
    # return x_hat: (batch, 15, 7)
    #NOTE: Base VAE
    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        x_hat = x_hat.view(-1, self.opt.n_strikes, self.opt.n_expiries)
        return x_hat

    # x:     (batch, 105)
    #        original flattened input
    # x_hat: (batch, 15, 7)
    #        reconstructed surface from forward()
    # return: total, recon, kld, arbitrage
    #         calar tensors
    def loss(self, x, x_hat):
        x_2d = x.view(-1, self.opt.n_strikes, self.opt.n_expiries)

        # Reconstruction
        # MSE across all 105 cells
        loss_recon = nn.functional.mse_loss(x_hat, x_2d, reduction='mean')

        # KL divergence from encoder.forward()
        loss_kld = self.encoder.kld

        # Arbitrage penalty
        # total_variance[i, j] = IV[i,j]^2 * expiry_days[j] / 365
        # must be non-decreasing in j (expiry axis)
        expiry_days = torch.tensor(self.opt.expiry_buckets, dtype=torch.float32, device=x_hat.device)
        tv = x_hat ** 2 * (expiry_days / 365).unsqueeze(0).unsqueeze(0)
        calendar_violations = torch.relu(tv[:, :, :-1] - tv[:, :, 1:])
        loss_arbitrage = (calendar_violations ** 2).mean()

        total = (
            loss_recon
            + self.encoder.kld_weight * loss_kld
            + self.opt.lambda_arbitrage * loss_arbitrage
        )
        return total, loss_recon, loss_kld, loss_arbitrage