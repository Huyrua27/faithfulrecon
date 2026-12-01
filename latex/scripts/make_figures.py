"""Sinh các hình của báo cáo từ dữ liệu có sẵn trong repo (results/v3) và mô hình nhiễu (frecon/data/photometric.py).

Chạy từ thư mục gốc của repo:  python latex/scripts/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from frecon.data.photometric import apply, sample_params  # noqa: E402

OUT = ROOT / "latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})
C_VAN, C_AFF, C_GC, C_ACC = "#8E9AAF", "#2E77D0", "#E8692F", "#1BA37A"


# ---------------------------------------------------------------- 1. mô hình nhiễu
def field(kind, H, W, mask, rng, stops=1.0, vignette=0.5):
    """Bản sao của _field trong bản vá P-B / P-C (notebook v4/v5)."""
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    if kind == "poly":
        c = rng.uniform(-1, 1, 5)
        F = c[0] * xx + c[1] * yy + c[2] * xx ** 2 + c[3] * xx * yy + c[4] * yy ** 2
        F = F - F[mask].mean()
        F = F / (np.abs(F[mask]).max() + 1e-8) * stops * rng.uniform(0.5, 1.0)
        r2 = xx ** 2 + yy ** 2
        F = F - rng.uniform(0, vignette) * stops * (r2 - r2[mask].mean())
        return F[..., None] * (1 + rng.uniform(-0.15, 0.15, 3))
    F = np.zeros((H, W, 3))
    ys, xs = np.nonzero(mask)
    Y, X = np.arange(H)[:, None], np.arange(W)[None]
    for _ in range(int(rng.integers(3, 7))):
        k = int(rng.integers(len(ys)))
        s = rng.uniform(0.04, 0.15) * max(H, W)
        amp = rng.uniform(0.5, 1.0) * stops * (1 if rng.uniform() < 0.5 else -1)
        g = np.exp(-((Y - ys[k]) ** 2 + (X - xs[k]) ** 2) / (2 * s * s))
        F += g[..., None] * amp * (1 + rng.uniform(-0.3, 0.3, 3))
    return F


def toy_object(H=150, W=200, shift=0.0):
    """Ảnh tổng hợp: vật thể elip có vân và tô bóng trên nền trắng (chỉ để minh hoạ mô hình nhiễu)."""
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1.33, 1.33, W), indexing="ij")
    xx = xx + shift
    r2 = (xx / 0.95) ** 2 + (yy / 0.8) ** 2
    mask = r2 < 1
    shade = np.clip(np.sqrt(np.clip(1 - r2, 0, 1)) * 0.75 + 0.15, 0, 1)
    tex = 0.5 + 0.5 * np.sin(9 * xx) * np.cos(7 * yy)
    base = np.stack([0.75 * shade * (0.6 + 0.4 * tex), 0.55 * shade * (0.7 + 0.3 * tex), 0.35 * shade], -1)
    img = np.where(mask[..., None], base, 1.0)
    return img.astype(np.float32), mask


def fig_perturb():
    views = [-0.25, 0.0, 0.25]
    isp = sample_params(len(views), exposure_stops=1.0, wb=0.15, gamma=0.20, seed=0)
    rows = ["Ảnh sạch", "P-A (ISP toàn cục)", "P-B (trường đa thức)", "P-C (đốm cục bộ)", "P-AC (P-A rồi P-C)"]
    fig, axs = plt.subplots(len(rows), len(views), figsize=(7.2, 9.0))
    for k, sh in enumerate(views):
        img, m = toy_object(shift=sh)
        t, mt = torch.from_numpy(img), torch.from_numpy(m)
        pa = apply(t, mt, isp[k]).numpy()
        Fb = field("poly", *m.shape, m, np.random.default_rng(101 + k))
        Fc = field("blobs", *m.shape, m, np.random.default_rng(202 + k))
        pb = np.where(m[..., None], np.clip(img * 2.0 ** Fb, 0, 1), img)
        pc = np.where(m[..., None], np.clip(img * 2.0 ** Fc, 0, 1), img)
        pac = np.where(m[..., None], np.clip(pa * 2.0 ** Fc, 0, 1), pa)
        for r, im in enumerate((img, pa, pb, pc, pac)):
            axs[r, k].imshow(im); axs[r, k].set_xticks([]); axs[r, k].set_yticks([])
            for sp in axs[r, k].spines.values(): sp.set_visible(False)
            if k == 0:
                axs[r, k].set_ylabel(rows[r], fontsize=9)
        axs[0, k].set_title(f"view {k + 1}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_perturb.png"); plt.close(fig)


# ---------------------------------------------------------------- dữ liệu v3
V3 = pd.read_csv(ROOT / "results" / "v3" / "v3_with_delta.csv")
V3["scan_i"] = V3.scan.str.extract(r"(\d+)")[0].astype(int)


def per_scan(tag, level, col):
    d = V3[(V3.tags == tag) & (V3.level == level)]
    return d.groupby("scan_i")[col].mean()


def fig_gc_cost():
    """GC-ILA trên 15 scan: PSNR trên ảnh sạch (chi phí) và dưới nhiễu mạnh (lợi ích), so với 3DGS gốc."""
    cost = per_scan("_std_gc_sat", "none", "psnr") - per_scan("_std", "none", "psnr")
    gain = per_scan("_std_gc_sat", "strong", "psnr") - per_scan("_std", "strong", "psnr")
    dF = per_scan("_std_gc_sat", "none", "fscore_010") - per_scan("_std", "none", "fscore_010")
    order = cost.sort_values().index
    y = np.arange(len(order))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
    axs[0].barh(y, cost[order], color=C_GC); axs[0].axvline(0, color="k", lw=0.8)
    axs[0].axvline(cost.median(), color="k", ls="--", lw=0.8)
    axs[0].set_xlabel("ΔPSNR ảnh sạch: GC-ILA − gốc (dB)")
    axs[0].set_yticks(y, [f"scan{s}" for s in order])
    axs[0].text(cost.median(), len(order) - 0.3, f" trung vị {cost.median():+.2f}", fontsize=8)
    axs[1].barh(y - 0.2, gain[order], height=0.4, color=C_ACC, label="ΔPSNR, nhiễu strong (dB)")
    axs[1].barh(y + 0.2, 100 * dF[order], height=0.4, color=C_AFF, label="ΔF-score ảnh sạch (×100)")
    axs[1].axvline(0, color="k", lw=0.8); axs[1].legend(fontsize=8, loc="lower right")
    axs[1].set_xlabel("GC-ILA − gốc")
    fig.tight_layout(); fig.savefig(OUT / "fig_gc_cost.png"); plt.close(fig)
    return cost, gain


B_TAGS = [("_std_e2b_capoff", "B1 chặn độ mờ (ngoài bề mặt)"), ("_std_e2b_posoff", "B2 đóng băng vị trí"),
          ("_std_e2b_cpoff", "B3 cả hai"), ("_std_e2b_caprand", "B4 đối chứng ngẫu nhiên"),
          ("_std_e2b_capnear", "B5 đối chứng gần bề mặt")]
A_TAGS = [("_std_e2a_fop", "độ mờ"), ("_std_e2a_fmu", "vị trí"), ("_std_e2a_fsc", "kích thước"),
          ("_std_e2a_frot", "hướng"), ("_std_e2a_fcol", "màu (DC + SH)")]
SE = [63, 83, 65, 114]


def fig_causal():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ctl = per_scan("_std_e2p", "strong", "dW")
    w = 0.16
    for j, (t, lab) in enumerate(B_TAGS):
        red = 1 - per_scan(t, "strong", "dW") / ctl
        axs[0].bar(np.arange(len(SE)) + (j - 2) * w, [red.get(s, np.nan) for s in SE], w, label=lab)
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_xticks(range(len(SE)), [f"scan{s}" for s in SE])
    axs[0].set_ylabel("mức giảm ΔW so với đối chứng B0")
    axs[0].set_title("(a) Can thiệp chọn lọc theo nhãn GT (từ vòng 0)", fontsize=10)
    axs[0].legend(fontsize=7, ncol=1, loc="upper left")
    ctl_a = per_scan("_std_e2a_ctl", "strong", "dW")
    for j, (t, lab) in enumerate(A_TAGS):
        r = per_scan(t, "strong", "dW") / ctl_a
        axs[1].bar(np.arange(len(SE)) + (j - 2) * w, [r.get(s, np.nan) for s in SE], w, label=lab)
    axs[1].axhline(1, color="k", lw=0.8, ls="--")
    axs[1].set_xticks(range(len(SE)), [f"scan{s}" for s in SE])
    axs[1].set_ylabel("tỉ lệ ΔW so với nhánh không đóng băng")
    axs[1].set_title("(b) Đóng băng toàn cục một thuộc tính từ vòng 500", fontsize=10)
    axs[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_causal.png"); plt.close(fig)


def fig_traj():
    g = pd.read_csv(ROOT / "results" / "v3" / "v3_gstats.csv")
    g["tags"] = g.run.str.extract(r"_std(_.+?)_dtu")[0]
    g["level"] = g.run.str.extract(r"v3_(none|strong)_")[0]
    sn = pd.read_csv(ROOT / "results" / "v3" / "v3_snaps.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for tag, lab, c in (("_e2p", "3DGS gốc", "k"), ("_e2b_capoff", "B1 chặn độ mờ", C_GC)):
        for lvl, ls in (("none", "--"), ("strong", "-")):
            q = g[(g.tags == tag) & (g.level == lvl)].groupby("step")
            axs[0].plot(q.mass_off.mean().index, q.mass_off.mean().values, ls, color=c, label=f"{lab}, {lvl}")
            axs[1].plot(q.a_off.mean().index, q.a_off.mean().values, ls, color=c, label=f"{lab}, {lvl}")
    axs[0].set_title("Tỉ lệ khối lượng độ mờ ngoài bề mặt", fontsize=10)
    axs[1].set_title("Độ mờ trung bình của Gaussian ngoài bề mặt", fontsize=10)
    for tag, lab, c in (("_std_e2p", "3DGS gốc (B0)", "k"), ("_std_e2b_capoff", "B1 chặn độ mờ", C_GC),
                        ("_std_e2b_caprand", "B4 đối chứng ngẫu nhiên", C_AFF)):
        s = sn[sn.tags == tag]
        p = s.pivot_table(index=["scan", "seed", "step"], columns="level", values="wfloat_01")
        if {"none", "strong"} <= set(p.columns):
            d = (p["strong"] - p["none"]).groupby("step").mean()
            axs[2].plot(d.index, d.values, "o-", color=c, ms=3, label=lab)
    axs[2].set_title("ΔW_float(t) = W(strong) − W(none)", fontsize=10)
    for a in axs:
        a.set_xlabel("vòng lặp"); a.axvline(3000, color="0.7", lw=0.8); a.grid(alpha=0.3)
    axs[0].legend(fontsize=7); axs[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_traj.png"); plt.close(fig)


if __name__ == "__main__":
    fig_perturb()
    c, g_ = fig_gc_cost()
    print(f"GC-ILA: PSNR sạch trung vị {c.median():+.2f} dB (min {c.min():+.2f}); PSNR strong trung vị {g_.median():+.2f} dB")
    fig_causal()
    fig_traj()
    print("ok ->", OUT)
