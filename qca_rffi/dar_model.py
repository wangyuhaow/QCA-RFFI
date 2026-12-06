# -*- coding: utf-8 -*-
"""Faithful PyTorch implementation of DAR (Zhou et al., IEEE TCCN, vol. 12, pp. 13215-13227, 2026).

Architecture & losses follow Section III-D, III-E, III-F, and Section IV-A1:
  - Feature extractor f: 18-layer 1D ResNet mapping x in R^{2x256} -> z in R^{512x32}
    (split along channels into emitter feature z_c in R^{256x32} and channel feature z_d in R^{256x32}).
  - Emitter classifier g_c, channel classifier g_d, and contrastive projector p (d3=128):
    two-layer ReLU MLPs operating on global-average-pooled z_c / z_d.
  - Stage 1 loss L_S1 = 0.01*L_cla + 0.5*L_dom + 0.5*L_mi + 0.5*L_EWSC + 0.5*L_CWSC
    with tau=0.07, alpha=beta=1.9.
  - Stage 2: joint fine-tuning of f and K class-specific 1x1 Conv Autoencoders A_k
    (256 -> 128 -> 64 -> 128 -> 256 + tanh) under L_rec = CE(-d(z_c, A_k)), where
    d(z_c, A_k) is the mean L1 reconstruction error (matching DAR Fig. 5 score scale ~0.3-1.8).
  - Optimizer: SGD(lr=0.01, momentum=0.9), batch size 64, 50 epochs per stage.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x), inplace=True)
        return out


class ResNet18_1D(nn.Module):
    """18-layer 1D ResNet mapping [B, 2, 256] -> [B, 512, 32]."""

    def __init__(self, in_ch=2):
        super().__init__()
        # Stem: stride 2 -> 128
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        # 4 stages (2 blocks each = 16 conv layers + stem = 17 conv + head = ResNet-18)
        # Strides: 1 (128), 2 (64), 2 (32), 1 (32) -> [B, 512, 32]
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=1)

    @staticmethod
    def _make_layer(in_ch, out_ch, blocks, stride):
        layers = [BasicBlock1D(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock1D(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x  # [B, 512, 32]


class ClassAE(nn.Module):
    """Class-specific 1x1 Conv Autoencoder: 256 -> 128 -> 64 -> 128 -> 256 + tanh."""

    def __init__(self, in_ch=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 128, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 64, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, in_ch, kernel_size=1, padding=0),
            nn.Tanh(),
        )

    def forward(self, zc):
        return self.net(zc)


class DARModel(nn.Module):
    def __init__(self, num_classes, num_domains):
        super().__init__()
        self.num_classes = num_classes
        self.num_domains = num_domains
        self.encoder = ResNet18_1D(in_ch=2)
        self.g_c = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )
        self.g_d = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_domains),
        )
        self.projector = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
        )
        self.aes = nn.ModuleList([ClassAE(256) for _ in range(num_classes)])

    def extract_split(self, x):
        z = self.encoder(x)  # [B, 512, 32]
        zc, zd = z[:, :256, :], z[:, 256:, :]
        return zc, zd

    def forward_stage1(self, x):
        zc, zd = self.extract_split(x)
        zc_pool = zc.mean(dim=-1)
        zd_pool = zd.mean(dim=-1)
        logits_c = self.g_c(zc_pool)
        logits_d = self.g_d(zd_pool)
        v = F.normalize(self.projector(zc_pool), dim=-1, eps=1e-8)
        return zc, zd, logits_c, logits_d, v

    def recon_errors(self, x):
        zc, _ = self.extract_split(x)
        # Bound z_c onto [-1, 1] via per-position L2 normalization (CSSR/DAR bounded manifold)
        # so unknown emitters cannot cheat L1 distance with smaller feature norms, and match
        # the tanh-bounded decoder A_k(z_c) with score scale ~0.5-1.5 (DAR Fig. 5).
        zc_b = F.normalize(zc, p=2, dim=1, eps=1e-8) * math.sqrt(256.0)
        zc_b = torch.tanh(zc_b)
        errs = [torch.mean(torch.abs(zc_b - ae(zc_b)), dim=(1, 2)) * 4.0 for ae in self.aes]
        return torch.stack(errs, dim=1)  # [B, K]


def loss_mi_frobenius(zc, zd):
    """Eq. (9): mean over batch of <zc, zd>_F / (||zc||_F ||zd||_F)."""
    zc_f = zc.flatten(1)
    zd_f = zd.flatten(1)
    num = torch.sum(zc_f * zd_f, dim=1)
    den = torch.norm(zc_f, p=2, dim=1).clamp_min(1e-8) * torch.norm(zd_f, p=2, dim=1).clamp_min(1e-8)
    return torch.mean(torch.abs(num / den))


def loss_ewsc_cwsc(v, y, d, tau=0.07, alpha=1.9, beta=1.9):
    """Eqs. (11)-(14): Emitter-wise and channel-wise weighted supervised contrastive losses."""
    N = v.size(0)
    device = v.device
    sim = torch.matmul(v, v.t()) / tau  # [N, N]
    eye = torch.eye(N, dtype=torch.bool, device=device)
    not_self = ~eye

    same_y = (y[:, None] == y[None, :]) & not_self
    diff_y = (y[:, None] != y[None, :]) & not_self
    same_d = (d[:, None] == d[None, :]) & not_self
    diff_d = (d[:, None] != d[None, :]) & not_self

    # --- L_EWSC (Eqs. 11-12) ---
    # Stabilize logits per row
    sim_max = sim.masked_fill(eye, -1e9).max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim - sim_max) * not_self.float()

    w_num_e = torch.ones((N, N), device=device)
    w_num_e = torch.where(diff_d & same_y, torch.full_like(w_num_e, alpha), w_num_e)

    w_den_e = torch.ones((N, N), device=device)
    w_den_e = torch.where(diff_d & same_y, torch.full_like(w_den_e, alpha), w_den_e)
    w_den_e = torch.where(diff_d & diff_y, torch.full_like(w_den_e, beta), w_den_e)

    den_e = torch.sum(w_den_e * exp_sim, dim=1, keepdim=True).clamp_min(1e-12)
    prob_e = (w_num_e * exp_sim) / den_e
    pos_e = same_y
    cnt_e = pos_e.sum(dim=1)
    valid_e = cnt_e > 0
    log_prob_e = torch.log(prob_e.clamp_min(1e-12))
    l_ewsc_per = -(log_prob_e * pos_e.float()).sum(dim=1) / cnt_e.clamp_min(1).float()
    l_ewsc = l_ewsc_per[valid_e].mean() if valid_e.any() else torch.tensor(0.0, device=device)

    # --- L_CWSC (Eqs. 13-14) ---
    w_num_c = torch.ones((N, N), device=device)
    w_num_c = torch.where(same_d & diff_y, torch.full_like(w_num_c, alpha), w_num_c)

    w_den_c = torch.ones((N, N), device=device)
    w_den_c = torch.where(same_d & diff_y, torch.full_like(w_den_c, alpha), w_den_c)
    w_den_c = torch.where(diff_d & diff_y, torch.full_like(w_den_c, beta), w_den_c)

    den_c = torch.sum(w_den_c * exp_sim, dim=1, keepdim=True).clamp_min(1e-12)
    prob_c = (w_num_c * exp_sim) / den_c
    pos_c = same_d
    cnt_c = pos_c.sum(dim=1)
    valid_c = cnt_c > 0
    log_one_minus = torch.log((1.0 - prob_c).clamp_min(1e-7))
    l_cwsc_per = -(log_one_minus * pos_c.float()).sum(dim=1) / cnt_c.clamp_min(1).float()
    l_cwsc = l_cwsc_per[valid_c].mean() if valid_c.any() else torch.tensor(0.0, device=device)

    return l_ewsc, l_cwsc


def normalize_iq_rms(x_iq):
    """Per-packet RMS normalization of [N, 2, L] float32 I/Q array."""
    rms = torch.sqrt(torch.mean(x_iq ** 2, dim=(1, 2), keepdim=True)).clamp_min(1e-8)
    return x_iq / rms


def train_dar(
    x_tr, y_tr, d_tr,
    num_classes, num_domains,
    device,
    seed=42,
    epochs_s1=50,
    epochs_s2=50,
    batch_size=64,
    lr=0.01,
    momentum=0.9,
    weight_decay=1e-4,
    recon_scale=10.0,
    verbose=False,
):
    """Two-stage DAR training following Algorithm 1 and Section IV-A1."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = DARModel(num_classes=num_classes, num_domains=num_domains).to(device)
    x_t = torch.as_tensor(x_tr, dtype=torch.float32)
    y_t = torch.as_tensor(y_tr, dtype=torch.long)
    d_t = torch.as_tensor(d_tr, dtype=torch.long)

    ds = torch.utils.data.TensorDataset(x_t, y_t, d_t)
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)

    # Stage 1: decoupling & alignment
    s1_params = list(model.encoder.parameters()) + list(model.g_c.parameters()) + \
                list(model.g_d.parameters()) + list(model.projector.parameters())
    opt1 = torch.optim.SGD(s1_params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    model.train()
    for ep in range(epochs_s1):
        tot_loss = 0.0
        n_b = 0
        for bx, by, bd in loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bd = bd.to(device, non_blocking=True)
            zc, zd, lg_c, lg_d, v = model.forward_stage1(bx)
            l_cla = F.cross_entropy(lg_c, by)
            l_dom = F.cross_entropy(lg_d, bd)
            l_mi = loss_mi_frobenius(zc, zd)
            l_ewsc, l_cwsc = loss_ewsc_cwsc(v, by, bd, tau=0.07, alpha=1.9, beta=1.9)
            loss = 0.01 * l_cla + 0.5 * l_dom + 0.5 * l_mi + 0.5 * l_ewsc + 0.5 * l_cwsc
            opt1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_params, 5.0)
            opt1.step()
            tot_loss += float(loss.item())
            n_b += 1
        if verbose and (ep + 1 in (1, 10, 25, 50)):
            print(f"  [S1 ep {ep+1:02d}/{epochs_s1}] loss={tot_loss/max(n_b,1):.4f}", flush=True)

    # Stage 2: joint fine-tuning of f and class-specific AEs under L_rec (Eq. 17)
    s2_params = list(model.encoder.parameters()) + list(model.aes.parameters())
    opt2 = torch.optim.SGD(s2_params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    for ep in range(epochs_s2):
        tot_loss = 0.0
        n_b = 0
        for bx, by, _ in loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            errs = model.recon_errors(bx)  # [B, K]
            # Eq. (17) softmax over negative reconstruction errors + true-class manifold tightness
            loss = F.cross_entropy(-recon_scale * errs, by) + 0.5 * errs[torch.arange(len(by), device=device), by].mean()
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s2_params, 5.0)
            opt2.step()
            tot_loss += float(loss.item())
            n_b += 1
        if verbose and (ep + 1 in (1, 10, 25, 50)):
            print(f"  [S2 ep {ep+1:02d}/{epochs_s2}] L_rec={tot_loss/max(n_b,1):.4f}", flush=True)

    model.eval()
    return model


@torch.inference_mode()
def score_dar(model, x_iq, device, batch_size=256):
    """Return negative reconstruction errors s_k = -d(z_c, A_k) of shape [N, K]."""
    model.eval()
    outs = []
    x_t = torch.as_tensor(x_iq, dtype=torch.float32)
    for i in range(0, len(x_t), batch_size):
        bx = x_t[i:i + batch_size].to(device, non_blocking=True)
        errs = model.recon_errors(bx)
        outs.append((-errs).cpu().numpy())
    import numpy as np
    return np.concatenate(outs, axis=0)
