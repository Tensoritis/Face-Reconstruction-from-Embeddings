"""Full evaluation: L1/PSNR/SSIM/LPIPS(alex), identity cosine and retrieval, colour error, sharpness, FID/KID."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .appearance import colour_error
from .losses import make_lpips


def ssim(a, b, window=11, sigma=1.5):
    """a,b (B,3,H,W) in [0,1]; returns (B,) mean SSIM with a Gaussian window."""
    coords = torch.arange(window, dtype=a.dtype, device=a.device) - window // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    kernel = (g[:, None] * g[None, :] / g.sum() ** 2).expand(3, 1, window, window)
    conv = lambda x: F.conv2d(x, kernel, padding=window // 2, groups=3)
    mu_a, mu_b = conv(a), conv(b)
    var_a, var_b, cov = conv(a * a) - mu_a ** 2, conv(b * b) - mu_b ** 2, conv(a * b) - mu_a * mu_b
    c1, c2 = .01 ** 2, .03 ** 2
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return value.mean((1, 2, 3))


def laplacian_variance(x):
    """x (B,3,H,W) [0,1] -> (B,) variance of the Laplacian of the grey image (higher = sharper)."""
    grey = x.mean(1, keepdim=True)
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=x.device).view(1, 1, 3, 3)
    return F.conv2d(grey, k).var((1, 2, 3))


@torch.no_grad()
def generate(predict, dataset, device, batch=64):
    """Yields (indices, target [-1,1], prediction [-1,1]) batches over a V3Split."""
    for start in range(0, len(dataset), batch):
        idx = list(range(start, min(start + batch, len(dataset))))
        target = torch.stack([dataset[i][1] for i in idx]).to(device)
        code = dataset.codes[idx].to(device)
        yield idx, target, predict(code, target).clamp(-1, 1)


def identity_retrieval(query_emb, query_ident, gallery_emb, gallery_ident, ks=(1, 5)):
    sims = query_emb @ gallery_emb.T
    ranks = sims.argsort(1, descending=True)
    gallery_ident = np.asarray(gallery_ident)
    out = {}
    for k in ks:
        top = gallery_ident[ranks[:, :k].cpu().numpy()]
        out[f"top{k}"] = float(np.mean([q in row for q, row in zip(query_ident, top)]))
    return out


@torch.no_grad()
def evaluate_split(predict, dataset, device, recognizers, scorer, max_identities=1000, seed=0,
                   with_fid=True, gallery_out=None, fixed_ids=None, batch=64):
    """predict(code, target_image)->image. `scorer` names the recogniser used for identity metrics."""
    lp = make_lpips("alex", device)
    rows, gens, reals, recs, ids = [], [], [], [], []
    for idx, target, pred in generate(predict, dataset, device, batch):
        t01, p01 = (target + 1) / 2, (pred + 1) / 2
        l1 = (t01 - p01).abs().mean((1, 2, 3))
        mse = (t01 - p01).square().mean((1, 2, 3))
        row = {"l1": l1, "psnr": -10 * torch.log10(mse.clamp_min(1e-12)), "ssim": ssim(p01, t01),
               "lpips": lp(pred, target).flatten(), "sharp_ratio": laplacian_variance(p01) / laplacian_variance(t01).clamp_min(1e-9)}
        if scorer is not None:
            e_t, e_p = scorer(target), scorer(pred)
            row["id_cos"] = (e_t * e_p).sum(1)
            reals.append(e_t.cpu())
            recs.append(e_p.cpu())
        rows.append({k: v.cpu() for k, v in row.items()})
        ids.extend(idx)
        gens.append(pred.cpu())
    cat = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    metrics = {"images": len(ids), **{k: float(v.mean()) for k, v in cat.items()}}
    metrics["per_image_std"] = {k: float(v.std()) for k, v in cat.items()}
    # colour error on the same landmark-relative boxes used to build the appearance code
    if dataset.landmarks is not None:
        preds_u8 = ((torch.cat(gens) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
        errs = [colour_error(dataset.image_uint8(i), preds_u8[i], dataset.landmarks[i]) for i in range(len(ids))]
        metrics["colour_delta_e"] = {r: float(np.mean([e[r] for e in errs])) for r in ("skin", "hair", "iris")}
    if scorer is not None:
        metrics["identity"] = _retrieval(dataset, torch.cat(reals), torch.cat(recs), max_identities, seed)
    if with_fid:
        metrics["fid_kid"] = _fid_kid(dataset, torch.cat(gens), device)
    if gallery_out is not None:
        _gallery(dataset, torch.cat(gens), gallery_out, fixed_ids)
    return metrics


def _retrieval(dataset, real_emb, rec_emb, max_identities, seed):
    """Query = reconstruction of image i. Gallery = ONE real photo per identity, never the query's own photo.

    Identities need >=2 images so the true match is a different photo of the same person.
    """
    by_ident = {}
    for i, row in enumerate(dataset.rows):
        if row.get("identity"):
            by_ident.setdefault(row["identity"], []).append(i)
    usable = sorted(k for k, v in by_ident.items() if len(v) >= 2)
    if len(usable) < 10:
        return {"note": "fewer than 10 identities with >=2 images; retrieval skipped"}
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(usable, min(max_identities, len(usable)), replace=False).tolist())
    gallery_idx = [by_ident[k][0] for k in chosen]
    queries = [(i, k) for k in chosen for i in by_ident[k][1:]]
    q_idx, q_ident = [q[0] for q in queries], [q[1] for q in queries]
    result = identity_retrieval(rec_emb[q_idx], q_ident, real_emb[gallery_idx], chosen)
    sim_same = (rec_emb[q_idx] * real_emb[[gallery_idx[chosen.index(k)] for k in q_ident]]).sum(1)
    return {**result, "gallery_identities": len(chosen), "queries": len(queries), "chance_top1": 1 / len(chosen),
            "cos_to_same_person_photo": float(sim_same.mean())}


def _fid_kid(dataset, generated, device):
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
    except ImportError:
        return {"note": "install torchmetrics[image] (torch-fidelity) for FID/KID"}
    try:
        fid, kid = FrechetInceptionDistance(feature=2048, normalize=True).to(device), None
        subset = min(len(dataset), 5000)
        kid = KernelInceptionDistance(subset_size=min(1000, subset), normalize=True).to(device)
        for start in range(0, subset, 100):
            real = torch.stack([dataset[i][1] for i in range(start, min(start + 100, subset))]).to(device)
            fake = generated[start:start + len(real)].to(device)
            for metric in (fid, kid):
                metric.update((real + 1) / 2, real=True)
                metric.update((fake + 1) / 2, real=False)
        k_mean, k_std = kid.compute()
        return {"fid": float(fid.compute()), "kid_mean": float(k_mean), "kid_std": float(k_std), "images": subset}
    except Exception as exc:
        return {"note": f"FID/KID failed: {exc}"}


def _gallery(dataset, generated, path, fixed_ids):
    from PIL import Image
    n = len(dataset)
    pick = list(range(min(n, 32))) if fixed_ids is None else [i for i, r in enumerate(dataset.rows) if r["id"] in set(fixed_ids)][:64]
    size = dataset.size
    cols = min(16, len(pick))
    rows_n = math.ceil(len(pick) / cols)
    canvas = Image.new("RGB", (size * cols, size * rows_n * 2))
    for j, i in enumerate(pick):
        x, y = (j % cols) * size, (j // cols) * size * 2
        canvas.paste(Image.fromarray(dataset.image_uint8(i)), (x, y))
        out = ((generated[i] + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
        canvas.paste(Image.fromarray(out), (x, y + size))
    canvas.save(path)
