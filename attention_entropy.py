"""
PER-HEAD ATTENTION ENTROPY of the Performer blocks (heads ablation, 2/4/8/16 heads).
No retraining: uses saved checkpoints (model_best_auc.pkl), a few seeds, a fixed set of test videos.

Performer = FAVOR+ linear attention, so the attention matrix is never built. We REBUILD it from the
model's own query/key features:
        A_ij = phi(q_i) . phi(k_j)  /  sum_j phi(q_i) . phi(k_j)          (N = 16*10*10 = 1600 tokens)
and report, per head:
    ent       normalised entropy  H / log(N)   (1 = uniform/diffuse, 0 = one-hot/focused), mean over tokens
    ent_soft  same for exact softmax(QK^T/sqrt(d))  (what Performer approximates)  -- for reference
    redundancy  mean pairwise cosine similarity between the heads' attention maps (per block)
Only the GLOBAL (FAVOR+) heads are analysed. The local-window heads (min(8, heads//2) of them, last in the
head order) use exact windowed attention with relative-position embeddings and are excluded.
Fidelity check: A @ v must reproduce the Performer's own output for those heads (max rel. error stored; a
warning is printed if > 1e-3).

Run from the folder that contains runs/stride_*/ (UCF test list present), on the GPU node:
    python attention_entropy.py --all                    # every TPP-on decoupled-LSTM config in runs/ and runs1/ (3 seeds, 50 videos)
    python attention_entropy.py --all --runs_dirs runs1 ../STRIDE_UCF/runs   # heads runs + the 16-head runs from another project
    python attention_entropy.py --configs decoupled_noSE decoupled_noSE_heads4 ...
    python attention_entropy.py --plot_only              # tables + figures from saved JSONs

Outputs (attention_entropy/): <cfg>/seed_<seed>.json, entropy_summary.csv,
    fig_entropy_per_head.(png|pdf), fig_entropy_per_block.(png|pdf)
Needs torch >= 2.0 (forward pre-hooks with kwargs) and performer_pytorch.
"""

import os
import re
import glob
import json
import csv
import math
import argparse
from functools import partial
import numpy as np

OUT = "attention_entropy"
SEEDS_ALL = list(range(2021, 2036))


def find_seed_dirs_multi(config, runs_dirs):
    """seed -> ckpt dir, looking in every runs dir (e.g. runs and runs1)."""
    out = {}
    for rd in runs_dirs:
        for d in glob.glob(os.path.join(rd, f"stride_{config}", "ckpt1", "*seed*")):
            m = re.search(r"seed(\d+)", os.path.basename(d))
            if m and os.path.isdir(d):
                out[int(m.group(1))] = d
    return out


def label_of(cfg):
    """Base-config label as in the paper table: NoSE+DL, BiLSTM+DL, NoSE+BiLSTM+DL."""
    return ("NoSE+" if not cfg.get("use_se", False) else "") + ("BiLSTM+" if cfg.get("use_lstm", False) else "") + "DL"


# ------------------------------------------------------------------ analysis
def analyze(model, X, vids, device):
    import torch
    import torch.nn.functional as F
    from performer_pytorch.performer_pytorch import SelfAttention, softmax_kernel

    sas = [m for m in model.modules() if isinstance(m, SelfAttention)]
    store = [[] for _ in sas]                                    # per block: list of per-video dicts

    def make_hook(i, sa):
        def hook(mod, args, kwargs):
            x = args[0] if args else kwargs["x"]
            with torch.no_grad():
                b, n, _ = x.shape
                h, gh = mod.heads, mod.global_heads
                fa = mod.fast_attention
                assert not (fa.generalized_attention or fa.no_projection or fa.causal), "unsupported Performer variant"
                q, k, v = mod.to_q(x), mod.to_k(x), mod.to_v(x)
                q, k, v = [t.view(b, n, h, -1).permute(0, 2, 1, 3)[:, :gh] for t in (q, k, v)]   # global heads first
                kern = partial(softmax_kernel, projection_matrix=fa.projection_matrix, device=x.device)
                qf, kf = kern(q, is_query=True), kern(k, is_query=False)
                A = torch.einsum("bhid,bhjd->bhij", qf, kf)
                A = A / A.sum(-1, keepdim=True)                                       # implied FAVOR+ attention
                logN = math.log(n)
                ent = -(A * A.clamp_min(1e-12).log()).sum(-1) / logN                  # (b, gh, n)
                S = torch.softmax(torch.einsum("bhid,bhjd->bhij", q, k) * (q.shape[-1] ** -0.5), dim=-1)
                ent_s = -(S * S.clamp_min(1e-12).log()).sum(-1) / logN
                # fidelity: A @ v must equal the module's own FAVOR+ output
                ref = fa(q, k, v)
                err = ((torch.einsum("bhij,bhjd->bhid", A, v) - ref).abs().max() / (ref.abs().max() + 1e-12)).item()
                # redundancy: mean pairwise cosine between heads' attention maps
                red = None
                if gh >= 2:
                    Af = F.normalize(A[0].reshape(gh, -1), dim=1)
                    G = Af @ Af.T
                    red = float((G.sum() - gh) / (gh * (gh - 1)))
                store[i].append({"ent": ent[0].mean(-1).cpu().tolist(),
                                 "ent_tok_std": ent[0].std(-1).cpu().tolist(),
                                 "ent_soft": ent_s[0].mean(-1).cpu().tolist(),
                                 "redundancy": red, "fid_err": err})
        return hook

    handles = [sa.register_forward_pre_hook(make_hook(i, sa), with_kwargs=True) for i, sa in enumerate(sas)]
    model.eval()
    with torch.no_grad():
        for vi in vids:
            model(X[vi:vi + 1].to(device).float())
    for hd in handles:
        hd.remove()

    blocks = []
    for lst in store:
        if not lst:
            continue
        mean = lambda key: np.mean([d[key] for d in lst], axis=0).tolist()          # per head, mean over videos
        reds = [d["redundancy"] for d in lst if d["redundancy"] is not None]
        blocks.append({"ent": mean("ent"), "ent_tok_std": mean("ent_tok_std"), "ent_soft": mean("ent_soft"),
                       "redundancy": (float(np.mean(reds)) if reds else None),
                       "fid_err": float(max(d["fid_err"] for d in lst))})
    return {"blocks": blocks, "n_global_heads": len(blocks[0]["ent"]) if blocks else 0}


# ------------------------------------------------------------------ run
def run(configs, n_seeds, n_videos, test_list, force, runs_dirs, any_tpp):
    import torch
    from rescore_stride import parse_config_txt, build_model, _Args
    from dataset import SpatioTemporalDataset
    device = "cuda" if torch.cuda.is_available() else "cpu"

    args = _Args({"use_flow": False, "test_rgb_list": test_list, "test_flow_list": test_list, "batch_size": 16})
    ds = SpatioTemporalDataset(args, test_mode=True)
    print(f"Caching {len(ds)} test videos ...")
    X = torch.stack([ds[i][0].half() for i in range(len(ds))])
    y = np.array([int(float(ds[i][1])) for i in range(len(ds))])
    rng = np.random.RandomState(0)                                  # same videos for every model/seed
    take = lambda c, k: rng.choice(np.where(y == c)[0], size=min(k, int((y == c).sum())), replace=False)
    vids = np.sort(np.concatenate([take(0, n_videos // 2), take(1, n_videos // 2)]))
    print(f"{len(vids)} videos | device {device}")

    for c in configs:
        seeds = find_seed_dirs_multi(c, runs_dirs)
        os.makedirs(os.path.join(OUT, c), exist_ok=True)
        for seed in SEEDS_ALL[:n_seeds]:
            out = os.path.join(OUT, c, f"seed_{seed}.json")
            if seed not in seeds or (os.path.exists(out) and not force):
                continue
            sdir = seeds[seed]
            cfgs = sorted(glob.glob(os.path.join(sdir, "config_*.txt")))
            ck = os.path.join(sdir, "model_best_auc.pkl")
            if not cfgs or not os.path.exists(ck):
                continue
            cfg = parse_config_txt(cfgs[0])
            if not any_tpp and not cfg.get("use_tpp", False):
                print(f"{c} seed {seed}: use_tpp is False -- skipped (use --any_tpp to include)")
                continue
            model = build_model(cfg, device)
            model.load_state_dict(torch.load(ck, map_location=device))
            res = analyze(model, X, vids, device)
            heads = int(cfg.get("attn_heads", 16))
            res.update({"config": c, "seed": seed, "attn_heads": heads, "label": label_of(cfg)})
            json.dump(res, open(out, "w"))
            worst = max(b["fid_err"] for b in res["blocks"])
            flag = "" if worst < 1e-3 else "  <-- WARNING: implied attention does not reproduce module output"
            e = np.mean([np.mean(b["ent"]) for b in res["blocks"]])
            print(f"{c} (heads={heads}) seed {seed}: global heads {res['n_global_heads']} | "
                  f"mean norm. entropy {e:.3f} | fidelity err {worst:.1e}{flag}")
            del model


# ------------------------------------------------------------------ summary + plots
def load_all():
    R = []
    for f in sorted(glob.glob(os.path.join(OUT, "*", "seed_*.json"))):
        R.append(json.load(open(f)))
    return R


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = load_all()
    if not R:
        raise SystemExit("no results in attention_entropy/")
    labels = sorted({r["label"] for r in R})
    heads_all = sorted({r["attn_heads"] for r in R})
    colors = dict(zip(heads_all, ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]))
    save = lambda fig, n: [fig.savefig(os.path.join(OUT, f"{n}.{e}"), dpi=200, bbox_inches="tight") for e in ("png", "pdf")]
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    # CSV: one row per (label, heads)
    rows = []
    for lab in labels:
        for hd in heads_all:
            S = [r for r in R if r["label"] == lab and r["attn_heads"] == hd]
            if not S:
                continue
            seed_ent = [np.mean([np.mean(b["ent"]) for b in r["blocks"]]) for r in S]
            seed_soft = [np.mean([np.mean(b["ent_soft"]) for b in r["blocks"]]) for r in S]
            hmin = [np.min(np.mean([b["ent"] for b in r["blocks"]], axis=0)) for r in S]
            hmax = [np.max(np.mean([b["ent"] for b in r["blocks"]], axis=0)) for r in S]
            red = [np.mean([b["redundancy"] for b in r["blocks"] if b["redundancy"] is not None] or [np.nan]) for r in S]
            fid = max(max(b["fid_err"] for b in r["blocks"]) for r in S)
            rows.append([lab, hd, 128 // hd, S[0]["n_global_heads"], len(S),
                         f"{np.mean(seed_ent):.4f}", f"{sd(seed_ent):.4f}", f"{np.mean(seed_soft):.4f}",
                         f"{np.mean(hmin):.4f}", f"{np.mean(hmax):.4f}", f"{np.nanmean(red):.4f}", f"{fid:.1e}"])
    with open(os.path.join(OUT, "entropy_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["base_config", "heads", "d_k", "n_global_heads", "n_seeds", "entropy_mean", "entropy_seed_std",
                    "entropy_softmax_mean", "min_head_entropy", "max_head_entropy", "head_redundancy_cos", "max_fidelity_err"])
        w.writerows(rows)
    print(f"{'config':<14}{'heads':>6}{'d_k':>5}{'glob':>5}{'n':>3}{'entropy':>10}{'±seed':>8}{'softmax':>9}{'min/max head':>16}{'redund.':>9}{'fid':>9}")
    for r in rows:
        print(f"{r[0]:<14}{r[1]:>6}{r[2]:>5}{r[3]:>5}{r[4]:>3}{r[5]:>10}{r[6]:>8}{r[7]:>9}{r[8]+'/'+r[9]:>16}{r[10]:>9}{r[11]:>9}")

    # Fig 1: per-head entropy (each dot = one global head averaged over blocks, one seed)
    fig, axs = plt.subplots(1, len(labels), figsize=(4.2 * len(labels), 3.4), sharey=True, squeeze=False)
    for ax, lab in zip(axs[0], labels):
        for xi, hd in enumerate(heads_all):
            S = [r for r in R if r["label"] == lab and r["attn_heads"] == hd]
            if not S:
                continue
            pts = np.concatenate([np.mean([b["ent"] for b in r["blocks"]], axis=0) for r in S])
            ax.scatter(np.full(len(pts), xi) + np.random.RandomState(0).uniform(-0.12, 0.12, len(pts)),
                       pts, s=14, alpha=0.7, color=colors[hd])
            ax.plot([xi - 0.25, xi + 0.25], [pts.mean()] * 2, color="k", lw=1.5)
        ax.set_xticks(range(len(heads_all)))
        ax.set_xticklabels([f"{h}\n(d_k={128 // h})" for h in heads_all])
        ax.set_title(lab)
        ax.set_xlabel("heads")
    axs[0][0].set_ylabel("normalised attention entropy\n(1 = diffuse, 0 = focused)")
    fig.suptitle("Per-head attention entropy of the global (FAVOR+) heads; dots = heads x seeds, bar = mean", y=1.03)
    save(fig, "fig_entropy_per_head")

    # Fig 2: entropy per attention block
    fig, axs = plt.subplots(1, len(labels), figsize=(4.2 * len(labels), 3.2), sharey=True, squeeze=False)
    for ax, lab in zip(axs[0], labels):
        for hd in heads_all:
            S = [r for r in R if r["label"] == lab and r["attn_heads"] == hd]
            if not S:
                continue
            nb = min(len(r["blocks"]) for r in S)
            M = np.array([[np.mean(b["ent"]) for b in r["blocks"][:nb]] for r in S])
            ax.errorbar(range(1, nb + 1), M.mean(0), yerr=(M.std(0, ddof=1) if len(M) > 1 else 0), marker="o", ms=4,
                        capsize=2, color=colors[hd], label=f"{hd} heads")
        ax.set_title(lab)
        ax.set_xlabel("attention block")
        ax.set_xticks(range(1, 6))
    axs[0][0].set_ylabel("mean normalised entropy")
    axs[0][0].legend(frameon=False, fontsize=8)
    save(fig, "fig_entropy_per_block")
    print(f"wrote entropy_summary.csv + figures into {OUT}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--all", action="store_true", help="every decoupled-LSTM config folder under runs/")
    ap.add_argument("--n_seeds", type=int, default=3)
    ap.add_argument("--n_videos", type=int, default=50, help="stratified 50/50 test videos")
    ap.add_argument("--test_list", default="ucf_x3d_test.txt")
    ap.add_argument("--runs_dirs", nargs="+", default=["runs", "runs1"],
                    help="folders holding stride_<cfg>/ckpt1/ (default: runs runs1; add e.g. ../STRIDE_UCF/runs)")
    ap.add_argument("--any_tpp", action="store_true", help="also include configs trained with TPP off (default: TPP-on only)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plot_only", action="store_true")
    a = ap.parse_args()
    if not a.plot_only:
        from rescore_stride import parse_config_txt
        runs_dirs = [d for d in a.runs_dirs if os.path.isdir(d)]
        print("runs dirs:", runs_dirs)
        configs = list(a.configs)
        if a.all:
            for rd in runs_dirs:
                for d in sorted(glob.glob(os.path.join(rd, "stride_*"))):
                    c = os.path.basename(d)[len("stride_"):]
                    sd_ = find_seed_dirs_multi(c, [rd])
                    if not sd_:
                        continue
                    cf = sorted(glob.glob(os.path.join(sd_[min(sd_)], "config_*.txt")))
                    if not cf:
                        continue
                    cfg = parse_config_txt(cf[0])
                    if cfg.get("use_decoupled_lstm", False) and (a.any_tpp or cfg.get("use_tpp", False)):
                        configs.append(c)
        configs = sorted(set(configs))
        if not configs:
            raise SystemExit("give --configs <folders> or --all")
        print("configs:", configs)
        run(configs, a.n_seeds, a.n_videos, a.test_list, a.force, runs_dirs, a.any_tpp)
    plots()


if __name__ == "__main__":
    main()
