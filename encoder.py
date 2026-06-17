import torch
import torch.nn as nn

#NOTE: trained on surfaces_dataset.npy

# input: (batch, 105)
#        (15 moneyness x 7 expiry)

# output: z (batch, latent_dim)
#           sampled latent vector

# Compresses the surface into a distribution N(mu, sigma^2) in latent space

class VariationalEncoder(nn.Module):
    def __init__(self, opt):
        super().__init__()
        
        # 15 * 7 = 105
        input_dim  = opt.n_strikes * opt.n_expiries #NOTE: base VAE
        # input_dim  = opt.n_strikes * opt.n_expiries + opt.n_regimes #NOTE: cVAE
        latent_dim = opt.latent_dim

        # 105 -> 256 -> 128
        self.main = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.1),
        )

        # 2 outputs
        # mean and log variance of the latent distribution
        self.mu_layer = nn.Linear(128, latent_dim)
        self.logvar_layer = nn.Linear(128, latent_dim)

        # KL loss
        # VAE.loss() can retrieve it after forward()
        self.kld = 0
        
        # beta annealed to 1 during training
        self.kld_weight = 0.0

    #NOTE:
    # z = mu + epsilon in N(0, I) * std
    def reparameterise(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps


    # KL( N(mu, sigma^2) || N(0, I) ) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    # averaged over the batch
    # scaled by kld_weight (beta annealing)
    def compute_kld(self, mu, logvar):
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return self.kld_weight * kld.mean()

    # x: (batch, 105)
    # returns: (batch, latent_dim)
    def forward(self, x):
        h = self.main(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        z = self.reparameterise(mu, logvar)
        self.kld = self.compute_kld(mu, logvar)
        return z