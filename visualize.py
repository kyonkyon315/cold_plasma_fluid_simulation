#!/usr/bin/env python3
"""
結果可視化スクリプト

入力: 1ステップ分（または時系列）の場の値を書き出した CSV
  ヘッダ例: t,i,n,nu,u,E,j
    t  : 時刻（無次元）
    i  : セル番号 (0 .. NX+2*NGH-1, ゴースト含む)
    n, nu, u, E, j : 各変数

使い方:
  python3 visualize.py                                    # results.csv を figures/ に描画
  python3 visualize.py results.csv --ngh 2 --time 50      # 指定時刻のみ描画
  python3 visualize.py results.csv --ngh 2 --show         # 画面表示
  python3 visualize.py results.csv --kmax 20                # omega-k 図の表示範囲を指定
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load(path):
    df = pd.read_csv(path)
    required = {"t", "i"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV には列 {required} が必要です: {list(df.columns)}")
    return df


def select_time(df, t_target):
    times = df["t"].unique()
    t_near = times[np.argmin(np.abs(times - t_target))]
    return df[df["t"] == t_near].sort_values("i"), t_near


def strip_ghost(sub, ngh):
    """ゴーストセルを除いた物理領域のみ返す"""
    n_total = sub["i"].max() + 1
    mask = (sub["i"] >= ngh) & (sub["i"] < n_total - ngh)
    return sub[mask]


def plot_snapshot(sub, t, ngh, dx, out_path=None, show=False):
    phys = strip_ghost(sub, ngh)
    x = (phys["i"].to_numpy() - ngh) * dx if dx else phys["i"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    panels = [
        ("n", "number density n", axes[0, 0]),
        ("u", "velocity u", axes[0, 1]),
        ("E", "electric field E", axes[1, 0]),
        ("j", "current density j", axes[1, 1]),
    ]
    for col, title, ax in panels:
        if col in phys.columns:
            ax.plot(x, phys[col].to_numpy(), lw=1.5)
        ax.set_title(title)
        ax.set_ylabel(col)
        ax.grid(alpha=0.3)
    for ax in axes[1, :]:
        ax.set_xlabel("x" if dx else "cell")

    fig.suptitle(f"t = {t:.4g}")
    fig.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"saved: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_time_history(df, ngh, dx, var, out_path=None, show=False):
    """各時刻での空間平均・最大値の時間発展"""
    rows = []
    for t, g in df.groupby("t"):
        phys = strip_ghost(g, ngh)
        if var in phys.columns:
            rows.append((t, phys[var].mean(), phys[var].abs().max()))
    if not rows:
        return
    arr = np.array(rows)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(arr[:, 0], arr[:, 1], label=f"mean({var})")
    ax.plot(arr[:, 0], arr[:, 2], label=f"max|{var}|", ls="--")
    ax.set_xlabel("t")
    ax.set_ylabel(var)
    ax.set_title(f"time history of {var}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"saved: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_spacetime(df, ngh, dx, var, out_path=None, show=False):
    """x-t 平面のカラーマップ"""
    pivot = df.pivot_table(index="t", columns="i", values=var)
    pivot = pivot.sort_index(axis=1)
    phys_cols = [c for c in pivot.columns if ngh <= c < pivot.columns.max() + 1 - ngh]
    data = pivot[phys_cols].to_numpy()
    x = (np.array(phys_cols) - ngh) * dx if dx else np.array(phys_cols)
    t = pivot.index.to_numpy()

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.pcolormesh(x, t, data, shading="auto", cmap="RdBu_r")
    fig.colorbar(im, ax=ax, label=var)
    ax.set_xlabel("x" if dx else "cell")
    ax.set_ylabel("t")
    ax.set_title(f"{var}(x, t)")
    fig.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"saved: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_omega_k(df, ngh, dx, var, wmax=None, kmax=None, out_path=None, show=False):
    """x-t データを 2 次元 FFT して omega-k 図を描く"""
    pivot = df.pivot_table(index="t", columns="i", values=var).sort_index(axis=1)
    phys_cols = [c for c in pivot.columns if ngh <= c < pivot.columns.max() + 1 - ngh]
    data = pivot[phys_cols].to_numpy()
    t = pivot.index.to_numpy()
    if len(t) < 4:
        print(f"omega-k ({var}): 時刻数が足りないためスキップ")
        return

    # FFT は等間隔の時系列が必要なので、間隔が変わる点以降は使わない
    steps = np.diff(t)
    dt = np.median(steps)
    bad = np.flatnonzero(~np.isclose(steps, dt, rtol=1e-3))
    if bad.size:
        t, data = t[:bad[0] + 1], data[:bad[0] + 1]
        print(f"omega-k ({var}): 時間間隔が不均一なため t <= {t[-1]:.4g} のみ使用")
        if len(t) < 4:
            return

    nt, nx = data.shape
    window = np.hanning(nt)[:, None]
    spec = np.fft.fft2((data - data.mean()) * window)

    # numpy の符号規約は exp(-i(wt+kx)) 側なので、omega を反転して
    # exp(i(kx - wt)) の波が (k>0, omega>0) に現れるようにする
    spec = np.roll(spec[::-1, :], 1, axis=0)
    power = np.abs(np.fft.fftshift(spec)) ** 2

    omega = np.fft.fftshift(np.fft.fftfreq(nt, d=dt)) * 2 * np.pi
    k = np.fft.fftshift(np.fft.fftfreq(nx, d=dx if dx else 1.0)) * 2 * np.pi
    keep = omega >= 0
    omega, power = omega[keep], power[keep]

    if power.max() <= 0:
        print(f"omega-k ({var}): 変動がないためスキップ")
        return
    log_p = np.log10(power / power.max() + 1e-30)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.pcolormesh(k, omega, log_p, shading="auto", cmap="viridis", vmin=-8, vmax=0)
    fig.colorbar(im, ax=ax, label="log10(power / max)")
    ax.axhline(1.0, color="white", ls="--", lw=1, label=r"$\omega = \omega_{pe}$")
    ax.set_xlabel(r"$k x_0$" if dx else "k [rad/cell]")
    ax.set_ylabel(r"$\omega$")
    ax.set_title(f"omega-k diagram of {var}")
    if wmax:
        ax.set_ylim(0, wmax)
    if kmax:
        ax.set_xlim(-kmax, kmax)
    ax.legend(loc="upper right")
    fig.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"saved: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="プラズマ流体シミュレーション結果の可視化")
    p.add_argument("csv", nargs="?", default="results.csv", help="結果 CSV ファイル")
    p.add_argument("--ngh", type=int, default=2, help="ゴーストセル数 (main.cpp の NGH)")
    p.add_argument("--dx", type=float, default=0.005,
                   help="セル幅 dx/x0（main.cpp の dx、既定 0.005）。0 ならセル番号で表示")
    p.add_argument("--time", type=float, default=None, help="スナップショットの時刻（省略時は最後）")
    p.add_argument("--out", default="figures", help="画像の出力先ディレクトリ")
    p.add_argument("--wmax", type=float, default=np.pi, help="omega-k 図の omega の上限（既定 pi）")
    p.add_argument("--kmax", type=float, default=20 * np.pi, help="omega-k 図の |k x0| の上限（既定 20 pi）")
    p.add_argument("--show", action="store_true", help="画面に表示する")
    args = p.parse_args()

    df = load(args.csv)
    t_target = args.time if args.time is not None else df["t"].max()

    sub, t_used = select_time(df, t_target)
    plot_snapshot(sub, t_used, args.ngh, args.dx,
                  out_path=os.path.join(args.out, f"snapshot_t{t_used:.4g}.png"),
                  show=args.show)

    for var in ["n", "u", "E", "j"]:
        if var in df.columns:
            plot_time_history(df, args.ngh, args.dx, var,
                              out_path=os.path.join(args.out, f"history_{var}.png"),
                              show=args.show)
            if df["t"].nunique() > 1:
                plot_spacetime(df, args.ngh, args.dx, var,
                               out_path=os.path.join(args.out, f"spacetime_{var}.png"),
                               show=args.show)
                plot_omega_k(df, args.ngh, args.dx, var, args.wmax, args.kmax,
                             out_path=os.path.join(args.out, f"omega_k_{var}.png"),
                             show=args.show)


if __name__ == "__main__":
    main()
