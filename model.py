import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. Transformer VAE
# ==========================================
class TransformerVAE(nn.Module):
    """
    각 피처를 하나의 토큰으로 보고 Transformer로 피처 간 관계를 학습하는 VAE.
    (Batch, D) -> 토큰 (Batch, D, embed_dim) -> 잠재 벡터 (Batch, latent_dim) -> 복원 (Batch, D)
    """
    def __init__(self, input_dim, embed_dim=64, ff_dim=64, latent_dim=16, num_heads=4, num_layers=2):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim

        self.feature_embed = nn.Linear(1, embed_dim)
        # 피처마다 다른 위치 임베딩. 0으로 시작하면 모든 토큰이 같은 함수에서 출발하므로 작은 난수로 초기화
        self.pos_embed = nn.Parameter(torch.randn(1, input_dim, embed_dim) * 0.02)

        def make_stack():
            layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                               dim_feedforward=ff_dim, batch_first=True)
            return nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)

        self.transformer_encoder = make_stack()
        flatten_dim = input_dim * embed_dim
        self.fc_mu = nn.Linear(flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(flatten_dim, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, flatten_dim)
        self.transformer_decoder = make_stack()
        self.final_projection = nn.Linear(embed_dim, 1)

    def encode(self, x):
        h = self.feature_embed(x.unsqueeze(-1)) + self.pos_embed
        h = self.transformer_encoder(h).reshape(x.size(0), -1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z):
        h = self.fc_decode(z).view(-1, self.input_dim, self.embed_dim)
        h = self.transformer_decoder(h)
        return self.final_projection(h).squeeze(-1)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

def build_model(input_dim, config):
    return TransformerVAE(
        input_dim=input_dim,
        embed_dim=config['EMBED_DIM'],
        ff_dim=config['FF_DIM'],
        latent_dim=config['LATENT_DIM'],
        num_heads=config['NUM_HEADS'],
        num_layers=config['NUM_LAYERS'],
    )

# ==========================================
# 2. Loss (Recon + KLD + Contrastive)
# ==========================================
class LossFunction(nn.Module):
    """
    - Reconstruction: 정상 샘플에만 적용합니다. 사기 샘플까지 잘 복원하도록 학습하면
      "사기는 복원 오차가 크다"는 재구성 점수의 전제가 무너지기 때문입니다.
    - KLD: 모든 샘플에 적용 (잠재 공간 정규화).
    - Contrastive (점수에 쓰는 mu에 적용):
        * 정상-정상 쌍은 가깝게 (사기는 서로 다른 패턴일 수 있어 사기끼리는 당기지 않음)
        * 정상-사기 쌍은 margin 이상 멀게
      거리는 차원 수로 나눈 RMS 거리를 써서 LATENT_DIM이 바뀌어도 margin 의미가 유지되고,
      두 항은 각각 자기 쌍 개수로 평균하여 수가 많은 정상-정상 쌍이 손실을 독식하지 않게 합니다.
    """
    def __init__(self, kld_weight=0.01, contrastive_weight=0.1, margin=2.0):
        super().__init__()
        self.kld_weight = kld_weight
        self.contrastive_weight = contrastive_weight
        self.margin = margin

    def contrastive(self, mu, labels):
        normal = labels == 0
        dist_sq = (mu.unsqueeze(1) - mu.unsqueeze(0)).pow(2).mean(dim=-1)  # (B, B), 차원당 평균
        zero = mu.sum() * 0

        same_normal = normal.unsqueeze(1) & normal.unsqueeze(0)
        same_normal.fill_diagonal_(False)
        cross = normal.unsqueeze(1) ^ normal.unsqueeze(0)

        pos = dist_sq[same_normal].mean() if same_normal.any() else zero
        neg = (F.relu(self.margin - torch.sqrt(dist_sq[cross] + 1e-8)).pow(2).mean()
               if cross.any() else zero)
        return pos + neg

    def forward(self, recon_x, x, mu, logvar, labels):
        normal = labels == 0
        recon = F.l1_loss(recon_x[normal], x[normal]) if normal.any() else recon_x.sum() * 0
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        contrast = self.contrastive(mu, labels)

        total = recon + self.kld_weight * kld + self.contrastive_weight * contrast
        return total, {'recon': recon.item(), 'kld': kld.item(), 'contrast': contrast.item()}
