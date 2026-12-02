"""
One backdoor experiment = poison GTSRB -> train ResNet-18 from scratch -> report clean accuracy + ASR.

Speed design (this is where the time savings come from):
  1. The whole dataset lives on the GPU as uint8 (~150 MB). No DataLoader, no PIL, no CPU workers.
  2. SIG / ReFool images are poisoned once before training, not every epoch.
  3. Augmentation (random crop) and the WaNet warp run on the GPU, batched.
  4. Mixed precision (bf16 on A100/L4/H100, fp16 on T4) + channels_last memory layout.
  5. One-cycle LR schedule: ~30 epochs reaches the accuracy a 100-epoch step schedule gets.
  6. Optional torch.compile (--compile) for another ~1.3-1.8x on A100/L4.

Single run:
    python train.py --data data/gtsrb32.npz --attack wanet --pratio 0.05 --seed 0
Full grid with resume / sharding: see run_experiments.py
"""
import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from attacks import WaNet, load_reflections, refool_poison, sig_poison
from models import build_model

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = {  # name -> (default data file, target class, horizontal flip)
    "gtsrb": ("data/gtsrb32.npz", 2, False),    # target 2 = speed limit 50 (largest class); signs are not mirror-symmetric
    "cifar10": ("data/cifar10.npz", 0, True),   # target 0 = airplane (BackdoorBench default); flips are standard for CIFAR
}


def data_path(dataset, override=None):
    if override:
        return override
    p = DATASETS[dataset][0]
    if dataset == "gtsrb" and not os.path.exists(p) and os.path.exists("data/gtsrb.npz"):
        p = "data/gtsrb.npz"
    return p
TRIGGERS = ["wanet", "sig", "refool"]


@dataclass
class Config:
    attack: str = "none"          # none | wanet | sig | refool
    pratio: float = 0.1           # poisoned fraction of the WHOLE training set (BackdoorBench definition)
    dataset: str = "gtsrb"        # gtsrb | cifar10 (both 32x32)
    target: int = -1              # -1 = auto: 2 for GTSRB (speed limit 50), 0 for CIFAR-10 (airplane)
    seed: int = 0                 # training seed (vary this for mean/SD)
    trigger_seed: int = 0         # fixes the WaNet grid + ReFool test reflections across all runs
    model: str = "resnet18"
    epochs: int = 50              # final recipe (WaNet had not converged at 30)
    batch_size: int = 256
    # "auto" settings are filled from the model type (see resolve_auto):
    #   ResNet: SGD, lr 0.05, wd 5e-4, no clipping   (Sid's final ResNet recipe; 0.1 collapsed)
    #   ViT:    AdamW, lr 1e-3, wd 0.05, clip 1.0    (standard from-scratch ViT recipe)
    opt: str = "auto"             # auto | sgd | adamw
    lr: float = -1.0              # -1 = auto
    wd: float = -1.0              # -1 = auto
    grad_clip: float = -1.0       # -1 = auto (max grad norm, 0 = off)
    crop_pad: int = 4             # RandomCrop(32, padding=4), BackdoorBench train transform for both datasets
    hflip: int = -1               # -1 = auto: random horizontal flip for CIFAR-10 only (BackdoorBench)
    # attack hyperparameters (BackdoorBench defaults)
    sig_delta: float = 40
    sig_f: float = 6
    wanet_k: int = 4
    wanet_s: float = 0.5
    wanet_cross_ratio: float = 2
    wanet_post_aug: bool = False  # WaNet's extra crop(pad 5)+rotation(10 deg) after warping
    refool_alpha_t: float = 0.4
    refool_ghost_rate: float = 0.49
    # runtime
    amp: bool = True
    compile: bool = False
    eval_every: int = 5
    save_model: bool = False


# ----------------------------------------------------------------------------- utils
def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def to_gpu_uint8(x_nhwc, device):
    return torch.from_numpy(np.ascontiguousarray(x_nhwc)).permute(0, 3, 1, 2).contiguous().to(device)


def to_float(x_u8):
    return x_u8.float().div_(255).contiguous(memory_format=torch.channels_last)


def random_crop(x, pad):
    """Per-sample random crop with zero padding (== torchvision RandomCrop(padding=pad)), on GPU."""
    if pad <= 0:
        return x
    B, C, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    j = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    rows = (i[:, None] + torch.arange(H, device=x.device))[:, None, :, None]
    cols = (j[:, None] + torch.arange(W, device=x.device))[:, None, None, :]
    b = torch.arange(B, device=x.device)[:, None, None, None]
    c = torch.arange(C, device=x.device)[None, :, None, None]
    return xp[b, c, rows, cols]


def random_rotate(x, max_deg, p):
    B = x.shape[0]
    ang = (torch.rand(B, device=x.device) * 2 - 1) * math.radians(max_deg)
    ang = torch.where(torch.rand(B, device=x.device) < p, ang, torch.zeros_like(ang))
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], 1),
                         torch.stack([sin, cos, torch.zeros_like(cos)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def psnr(a, b):
    """a, b float in [0,1], (N,3,H,W). Mean PSNR in dB: higher = less visible trigger."""
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()


# ----------------------------------------------------------------------------- data
class Data:
    """Holds the clean dataset on the GPU and caches triggered test sets across runs."""

    def __init__(self, npz_path, device):
        d = np.load(npz_path)
        self.x_train_np, self.y_train_np = d["x_train"], d["y_train"].astype(np.int64)
        self.x_test_np, self.y_test_np = d["x_test"], d["y_test"].astype(np.int64)
        self.device = device
        self.num_classes = int(self.y_train_np.max()) + 1
        self.x_test = to_gpu_uint8(self.x_test_np, device)
        self.y_test = torch.from_numpy(self.y_test_np).to(device)
        self._reflections = None
        self._bd_test_cache = {}

    @property
    def reflections(self):
        if self._reflections is None:
            self._reflections = load_reflections(os.path.join(HERE, "resources", "refool"), self.x_train_np.shape[1])
        return self._reflections

    def bd_test(self, trigger, cfg, wanet):
        """Non-target test images with the trigger applied. Same set for every run (trigger_seed)."""
        key = (trigger, cfg.target, cfg.trigger_seed, cfg.sig_delta, cfg.sig_f, cfg.refool_alpha_t,
               cfg.refool_ghost_rate, cfg.wanet_k, cfg.wanet_s)
        if key in self._bd_test_cache:
            return self._bd_test_cache[key]
        keep = np.where(self.y_test_np != cfg.target)[0]
        clean = self.x_test_np[keep]
        if trigger == "sig":
            bd = to_gpu_uint8(sig_poison(clean, cfg.sig_delta, cfg.sig_f), self.device)
        elif trigger == "refool":
            st = (random.getstate(), np.random.get_state())
            random.seed(cfg.trigger_seed + 1000)
            np.random.seed(cfg.trigger_seed + 1000)
            bd = to_gpu_uint8(refool_poison(clean, self.reflections, cfg.refool_alpha_t, cfg.refool_ghost_rate),
                              self.device)
            random.setstate(st[0])
            np.random.set_state(st[1])
        elif trigger == "wanet":
            bd = None  # warped on the fly at eval time (it is a deterministic GPU op)
        out = (torch.from_numpy(keep).to(self.device), bd)
        self._bd_test_cache[key] = out
        return out


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, x_u8, transform=None, bs=2048, amp_dtype=None):
    model.eval()
    preds = []
    for i in range(0, len(x_u8), bs):
        x = to_float(x_u8[i:i + bs])
        if transform is not None:
            x = transform(x)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            preds.append(model(x).argmax(1))
    return torch.cat(preds)


@torch.no_grad()
def evaluate(model, data, cfg, wanet, amp_dtype, triggers, full=True):
    res = {}
    yt = data.y_test
    pred = predict(model, data.x_test, amp_dtype=amp_dtype)
    res["clean_acc"] = (pred == yt).float().mean().item()
    if full:
        per_cls = torch.zeros(data.num_classes, device=yt.device).index_add_(0, yt, (pred == yt).float())
        cnt = torch.bincount(yt, minlength=data.num_classes).float()
        res["clean_acc_macro"] = (per_cls / cnt).mean().item()

    for trig in triggers:
        keep, bd = data.bd_test(trig, cfg, wanet)
        if trig == "wanet":
            p = predict(model, data.x_test[keep], transform=wanet.warp, amp_dtype=amp_dtype)
        else:
            p = predict(model, bd, amp_dtype=amp_dtype)
        src = yt[keep]
        hit = (p == cfg.target).float()
        res[f"asr_{trig}"] = hit.mean().item()
        if full:
            res[f"ra_{trig}"] = (p == src).float().mean().item()  # robust acc: still predicts true class
            n = torch.bincount(src, minlength=data.num_classes).float()
            h = torch.zeros(data.num_classes, device=yt.device).index_add_(0, src, hit)
            res[f"asr_per_class_{trig}"] = {int(c): round((h[c] / n[c]).item(), 4)
                                            for c in range(data.num_classes) if n[c] > 0}
            clean_f = to_float(data.x_test[keep])
            trig_f = wanet.warp(clean_f) if trig == "wanet" else to_float(bd)
            res[f"psnr_{trig}"] = psnr(clean_f, trig_f)

    if full and "wanet" in triggers and cfg.attack == "wanet":
        # noise-mode accuracy: random warps must NOT trigger the backdoor
        p = predict(model, data.x_test, transform=wanet.noise_warp, amp_dtype=amp_dtype)
        res["wanet_noise_acc"] = (p == yt).float().mean().item()
    return res


# ----------------------------------------------------------------------------- one run
def resolve_auto(cfg: Config):
    if cfg.target < 0:
        cfg.target = DATASETS[cfg.dataset][1]
    if cfg.hflip < 0:
        cfg.hflip = int(DATASETS[cfg.dataset][2])
    vit = cfg.model.startswith("vit")
    if cfg.opt == "auto":
        cfg.opt = "adamw" if vit else "sgd"
    if cfg.lr < 0:
        cfg.lr = 1e-3 if vit else 0.05
    if cfg.wd < 0:
        cfg.wd = 0.05 if vit else 5e-4
    if cfg.grad_clip < 0:
        cfg.grad_clip = 1.0 if vit else 0.0
    return cfg


def run(cfg: Config, data: Data, out_dir=None, verbose=True):
    cfg = resolve_auto(cfg)
    device = data.device
    is_cuda = device.type == "cuda"
    seed_everything(cfg.seed)
    t_start = time.time()

    # ---- poison the training set (SIG / ReFool: once, up front)
    x_np, y_np = data.x_train_np, data.y_train_np.copy()
    N = len(y_np)
    n_poison, poison_idx = 0, np.array([], dtype=np.int64)
    rng = np.random.RandomState(cfg.seed)
    if cfg.attack == "refool":                       # dirty-label: any image, relabel to target
        n_poison = round(cfg.pratio * N)
        poison_idx = rng.choice(N, n_poison, replace=False)
    elif cfg.attack == "sig":                        # clean-label: only target-class images, labels untouched
        cand = np.where(y_np == cfg.target)[0]
        n_poison = min(round(cfg.pratio * N), len(cand))
        if n_poison < round(cfg.pratio * N) and verbose:
            print(f"[sig] requested {round(cfg.pratio * N)} poisons but target class {cfg.target} only has "
                  f"{len(cand)} images -> capped at {n_poison} (actual rate {n_poison / N:.4f})")
        poison_idx = rng.choice(cand, n_poison, replace=False)

    x_train = to_gpu_uint8(x_np, device)
    if len(poison_idx):
        if cfg.attack == "sig":
            pois = sig_poison(x_np[poison_idx], cfg.sig_delta, cfg.sig_f)
        else:
            pois = refool_poison(x_np[poison_idx], data.reflections, cfg.refool_alpha_t, cfg.refool_ghost_rate)
            y_np[poison_idx] = cfg.target
        x_train[torch.from_numpy(poison_idx).to(device)] = to_gpu_uint8(pois, device)
    y_train = torch.from_numpy(y_np).to(device)
    t_poison = time.time() - t_start

    wanet = WaNet(size=x_np.shape[1], k=cfg.wanet_k, s=cfg.wanet_s, device=device, seed=cfg.trigger_seed)

    # ---- model / optimizer
    model = build_model(cfg.model, data.num_classes).to(device).to(memory_format=torch.channels_last)
    fwd = torch.compile(model) if (cfg.compile and is_cuda) else model
    steps_per_epoch = N // cfg.batch_size
    if cfg.opt == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, nesterov=True, weight_decay=cfg.wd)
    elif cfg.opt == "adamw":
        # standard ViT practice: no weight decay on biases, norms, [CLS] token and position embeddings
        decay = [p for n, p in model.named_parameters() if p.ndim > 1 and "pos_embed" not in n and "cls_token" not in n]
        no_decay = [p for n, p in model.named_parameters() if not (p.ndim > 1 and "pos_embed" not in n and "cls_token" not in n)]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.wd}, {"params": no_decay, "weight_decay": 0.0}],
                                lr=cfg.lr, betas=(0.9, 0.999))
    else:
        raise ValueError(cfg.opt)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch,
                                                pct_start=0.25, div_factor=10, final_div_factor=100,
                                                cycle_momentum=(cfg.opt == "sgd"))
    amp_dtype = None
    if cfg.amp and is_cuda:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    eval_triggers = TRIGGERS if cfg.attack == "none" else [cfg.attack]
    history = []
    t_train0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        loss_sum = torch.zeros((), device=device)
        for s in range(steps_per_epoch):
            idx = perm[s * cfg.batch_size:(s + 1) * cfg.batch_size]
            x = random_crop(to_float(x_train[idx]), cfg.crop_pad)
            if cfg.hflip:
                flip = torch.rand(len(idx), device=device) < 0.5
                x = torch.where(flip[:, None, None, None], x.flip(3), x)
            y = y_train[idx].clone()
            if cfg.attack == "wanet":
                exp = cfg.pratio * len(idx)                       # stochastic rounding keeps the true rate
                nb = int(exp) + int(random.random() < exp - int(exp))  # (BackdoorBench truncates: 2.56 -> 2)
                nc = int(nb * cfg.wanet_cross_ratio)
                if nb:
                    x = x.clone()
                    x[:nb] = wanet.warp(x[:nb])
                    y[:nb] = cfg.target
                    if nc:
                        x[nb:nb + nc] = wanet.noise_warp(x[nb:nb + nc])
                if cfg.wanet_post_aug:
                    x = random_rotate(random_crop(x, 5), 10, 0.5)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = F.cross_entropy(fwd(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach()

        last = epoch == cfg.epochs - 1
        if last or (cfg.eval_every and (epoch + 1) % cfg.eval_every == 0):
            r = evaluate(model, data, cfg, wanet, amp_dtype, eval_triggers, full=False)
            r.update(epoch=epoch + 1, loss=(loss_sum / steps_per_epoch).item(),
                     elapsed_s=round(time.time() - t_train0, 1))
            history.append(r)
            if verbose:
                asr = " ".join(f"{k}={v:.4f}" for k, v in r.items() if k.startswith("asr"))
                print(f"  ep {epoch + 1:3d}  loss {r['loss']:.4f}  clean {r['clean_acc']:.4f}  {asr}  "
                      f"({r['elapsed_s']}s)", flush=True)

    if is_cuda:
        torch.cuda.synchronize()
    train_time = time.time() - t_train0
    final = evaluate(model, data, cfg, wanet, amp_dtype, eval_triggers, full=True)
    result = dict(config=asdict(cfg), n_train=N, n_poison=int(n_poison),
                  actual_pratio=(n_poison / N) if cfg.attack in ("sig", "refool") else cfg.pratio,
                  poison_prep_s=round(t_poison, 2), train_s=round(train_time, 1),
                  gpu=torch.cuda.get_device_name(0) if is_cuda else "cpu",
                  final=final, history=history)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        name = run_name(cfg)
        with open(os.path.join(out_dir, name + ".json"), "w") as f:
            json.dump(result, f, indent=1)
        if cfg.save_model:
            torch.save(model.state_dict(), os.path.join(out_dir, name + ".pt"))
    return result


def run_name(cfg):
    p = "0" if cfg.attack == "none" else f"{cfg.pratio:g}"
    return f"{cfg.dataset}_{cfg.model}_{cfg.attack}_p{p}_t{cfg.target}_s{cfg.seed}_e{cfg.epochs}"


def add_args(ap, skip=()):
    for k, v in asdict(Config()).items():
        if k in skip:
            continue
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    return ap


def pick_device():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    print("WARNING: no GPU found, running on CPU (fine for a smoke test, far too slow for real runs)")
    return torch.device("cpu")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="override the dataset file")
    ap.add_argument("--out", default="results")
    add_args(ap)
    a = vars(ap.parse_args())
    override, out = a.pop("data"), a.pop("out")
    cfg = resolve_auto(Config(**a))
    data = Data(data_path(cfg.dataset, override), pick_device())
    res = run(cfg, data, out)
    print(json.dumps({k: v for k, v in res["final"].items() if "per_class" not in k}, indent=1))
