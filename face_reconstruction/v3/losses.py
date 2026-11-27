"""Perceptual (LPIPS), identity (frozen recogniser) and adversarial losses.

Set V3_FAKE_NETS=1 to swap every pretrained network for a tiny random frozen conv net. That is only for
offline smoke tests of the training code; never use it for real runs (metrics are meaningless).
"""
from __future__ import annotations

import os

import torch
from torch import nn
import torch.nn.functional as F

FAKE = os.environ.get("V3_FAKE_NETS") == "1"


class _FakeFeatures(nn.Module):
    def __init__(self, out=32):
        super().__init__()
        torch.manual_seed(1234)
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.ReLU(), nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU())
        self.fc = nn.Linear(16, out)

    def forward(self, x):
        return self.fc(self.net(x).mean((2, 3)))


class FakeLPIPS(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = _FakeFeatures()

    def forward(self, a, b):
        return (self.f(a) - self.f(b)).pow(2).mean(1, keepdim=True).view(-1, 1, 1, 1)


def make_lpips(net="vgg", device="cpu"):
    if FAKE:
        model = FakeLPIPS()
    else:
        try:
            import lpips
        except ImportError:
            raise SystemExit("pip install lpips")
        model = lpips.LPIPS(net=net, verbose=False)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval().to(device)


class Recognizer(nn.Module):
    """Frozen, differentiable identity network. Input RGB in [-1,1]; output L2-normalised embedding."""

    def __init__(self, name, device="cpu"):
        super().__init__()
        self.name = name
        if FAKE:
            self.net, self.size = _FakeFeatures(64), 64
        elif name == "facenet":
            try:
                from facenet_pytorch import InceptionResnetV1
            except ImportError:
                raise SystemExit("pip install facenet-pytorch")
            self.net, self.size = InceptionResnetV1(pretrained="vggface2"), 160
        elif name == "adaface":
            import sys
            repo, ckpt = os.environ.get("ADAFACE_REPO"), os.environ.get("ADAFACE_CKPT")
            if not repo or not ckpt:
                raise RuntimeError("Set ADAFACE_REPO and ADAFACE_CKPT to use the adaface recogniser")
            sys.path.insert(0, repo)
            import net
            model = net.build_model(os.environ.get("ADAFACE_ARCH", "ir_101"))
            state = torch.load(ckpt, map_location="cpu")["state_dict"]
            model.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("model.")})
            self.net, self.size = model, 112
        else:
            raise ValueError(f"Unknown recogniser {name}")
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval().to(device)

    def forward(self, x):
        x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        if self.name == "adaface":
            x = x.flip(1)  # BGR
        out = self.net(x)
        out = out[0] if isinstance(out, tuple) else out
        return F.normalize(out, dim=1)


def available_recognizers(device="cpu"):
    found = {}
    for name in (["facenet"] if FAKE else ["adaface", "facenet"]):
        try:
            found[name] = Recognizer(name, device)
        except (Exception, SystemExit) as exc:
            print(f"recogniser {name} unavailable: {exc}")
    return found


def hinge_d(real, fake):
    return F.relu(1 - real).mean() + F.relu(1 + fake).mean()


def hinge_g(fake):
    return -fake.mean()


def adaptive_weight(rec_loss, gan_loss, last_weight, cap=1e4):
    """VQGAN-style: scale the GAN term so its gradient at the last layer matches the reconstruction gradient."""
    g_rec = torch.autograd.grad(rec_loss, last_weight, retain_graph=True)[0]
    g_gan = torch.autograd.grad(gan_loss, last_weight, retain_graph=True)[0]
    return (g_rec.norm() / (g_gan.norm() + 1e-4)).clamp(0, cap).detach()


def feature_matching(real_feats, fake_feats):
    return sum(F.l1_loss(f, r.detach()) for r, f in zip(real_feats, fake_feats)) / len(real_feats)
