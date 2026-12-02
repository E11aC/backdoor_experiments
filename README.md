# Backdoor experiments: ResNet-18 vs ViT-Small on GTSRB and CIFAR-10

One standardized setup for every run, matching the presentation:

| Setting | Value (same for all runs) |
|---|---|
| Image size | 32 x 32 (CIFAR-10 native; GTSRB resized once) |
| Normalization | pixels scaled to [0, 1], no mean/std (BackdoorBench) |
| Models | ResNet-18 (CIFAR-style 3x3 stem) and ViT-Small (4x4 patches = 64 patches, dim 384, 12 layers, 6 heads), both from scratch |
| Optimizer | ResNet: SGD, lr 0.05, wd 5e-4. ViT: AdamW, lr 1e-3, wd 0.05, grad clip 1.0 (picked automatically) |
| Training | 50 epochs, batch 256, one-cycle LR, random crop (pad 4); horizontal flip on CIFAR-10 only |
| Attacks | WaNet, SIG, ReFool (BackdoorBench defaults) at 0%, 1%, 5%, 10% poison, 3 seeds |
| Target class | GTSRB: 2 (speed limit 50). CIFAR-10: 0 (airplane) |

## Run it
    python prepare_data.py --dataset gtsrb --kaggle_dir path\to\kaggle\folder   # -> data/gtsrb32.npz
    python prepare_data.py --dataset cifar10                                     # downloads -> data/cifar10.npz

    python train.py --dataset cifar10 --model vit_small --attack none --epochs 5 --out results_test   # quick check

    # full grid = 2 datasets x 2 models x 30 runs = 120 runs. Split it, one person per line:
    python run_experiments.py --datasets gtsrb   --models resnet18  --seeds 0 1 2 --out results
    python run_experiments.py --datasets gtsrb   --models vit_small --seeds 0 1 2 --out results
    python run_experiments.py --datasets cifar10 --models resnet18  --seeds 0 1 2 --out results
    python run_experiments.py --datasets cifar10 --models vit_small --seeds 0 1 2 --out results

    python summarize.py --results results      # combine everyone's .json files in one folder first

Runs save as they finish and are skipped on restart. Result files are named
`<dataset>_<model>_<attack>_p<rate>_t<target>_s<seed>_e<epochs>.json`.

## Files
| File | What it does |
|---|---|
| `prepare_data.py` | GTSRB (Kaggle) or CIFAR-10 -> one 32x32 uint8 npz |
| `attacks.py` | SIG, ReFool, WaNet (bit-identical to BackdoorBench) |
| `models.py` | ResNet-18, ViT-Small, ViT-Tiny |
| `train.py` | one run: poison -> train -> clean acc, ASR, RA, per-class ASR, PSNR |
| `run_experiments.py` | the grid, resumable, `--shard i/n` to split further |
| `summarize.py` | mean +/- SD tables per dataset x model |
| `run_on_colab.ipynb` | same thing on a Colab GPU |
