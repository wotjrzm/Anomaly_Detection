"""VAE with an MLP encoder (default) or a per-feature-token Transformer encoder (E3 ablation)."""
import torch
import torch.nn as nn


def mlp(dims, bias=True, last_activation=True):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1], bias=bias))
        if last_activation or i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class TransformerEncoder(nn.Module):
    """Each feature is a token: value * w_i + b_i + feature embedding, then self-attention."""

    def __init__(self, input_dim, out_dim, embed_dim=32, num_heads=4, num_layers=2, ff_dim=64):
        super().__init__()
        self.value_weight = nn.Parameter(torch.randn(input_dim, embed_dim) * 0.02)
        self.value_bias = nn.Parameter(torch.zeros(input_dim, embed_dim))
        self.feature_embed = nn.Parameter(torch.randn(input_dim, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout=0.0, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.out = nn.Sequential(nn.Flatten(), nn.Linear(input_dim * embed_dim, out_dim), nn.ReLU())

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.value_weight + self.value_bias + self.feature_embed
        return self.out(self.transformer(tokens))


class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dims=(64, 32), latent_dim=8, encoder="mlp", transformer=None):
        super().__init__()
        hidden_dims = list(hidden_dims)
        if encoder == "mlp":
            self.encoder = mlp([input_dim] + hidden_dims)
        elif encoder == "transformer":
            self.encoder = TransformerEncoder(input_dim, hidden_dims[-1], **(transformer or {}))
        else:
            raise ValueError(f"Unknown encoder: {encoder}")
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        self.decoder = mlp([latent_dim] + hidden_dims[::-1] + [input_dim], last_activation=False)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return self.decode(z), mu, logvar


def build_vae(input_dim, model_cfg, **overrides):
    cfg = {**model_cfg, **overrides}
    return VAE(input_dim, cfg["hidden_dims"], cfg["latent_dim"], cfg["encoder"], cfg.get("transformer"))
