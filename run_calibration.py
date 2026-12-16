"""
Module:      run_calibration.py
Description: End-to-end demo: generate a noisy synthetic option smile for
             several expiries, calibrate raw SVI to each one with vega-style
             weights, check for static arbitrage, and save charts and a
             parameter table.

Author:      Sun Xue
Created:     2026-12-16
License:     MIT

Usage:
    python run_calibration.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from svi import (SVIParams, calibrate_svi, durrleman_g,
                 has_calendar_arbitrage, svi_implied_vol)

OUT = Path(__file__).parent / "figures"
RNG = np.random.default_rng(42)

# Expiries in years (1M, 2M, 3M, 6M, 9M, 1Y).
EXPIRIES = [1 / 12, 2 / 12, 3 / 12, 6 / 12, 9 / 12, 1.0]


def synthetic_market(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a realistic equity-style smile (negative skew, flattening with
    maturity) from a "true" SVI curve, then add bid-ask-like noise that is
    larger in the illiquid wings.
    """
    true = SVIParams(a=0.035 * t, b=0.10 * np.sqrt(t) + 0.02,
                     rho=-0.55, m=0.02, sigma=0.12 + 0.05 * t)
    width = 0.25 + 0.35 * np.sqrt(t)
    k = np.linspace(-width, 0.6 * width, 25)
    vol = svi_implied_vol(k, t, true)
    noise_scale = 0.002 + 0.008 * (k / width) ** 2       # wider in the wings
    mkt_vol = vol + RNG.normal(0.0, noise_scale)
    weights = np.exp(-0.5 * (k / (0.5 * width)) ** 2)    # vega-like weights
    return k, mkt_vol, weights


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fits, rows = [], []

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=False)
    for ax, t in zip(axes.flat, EXPIRIES):
        k, mkt_vol, wts = synthetic_market(t)
        p = calibrate_svi(k, mkt_vol, t, weights=wts)
        fits.append(p)

        k_fine = np.linspace(k.min(), k.max(), 300)
        fit_vol = svi_implied_vol(k, t, p)
        rmse = np.sqrt(np.average((fit_vol - mkt_vol) ** 2, weights=wts))
        butterfly_ok = bool(np.all(durrleman_g(k_fine, p) >= 0))
        rows.append((t, *p.as_array(), rmse * 1e4, butterfly_ok))

        ax.scatter(k, mkt_vol * 100, s=14 + 40 * wts, color="#9aa5b1",
                   label="Market quotes (size = weight)", zorder=2)
        ax.plot(k_fine, svi_implied_vol(k_fine, t, p) * 100,
                color="#1f5fa8", lw=2, label="SVI fit", zorder=3)
        ax.set_title(f"T = {t * 12:.0f}M   |   RMSE {rmse * 1e4:.0f} bp",
                     fontsize=10)
        ax.set_xlabel("log-moneyness  k = ln(K/F)")
        ax.set_ylabel("implied vol (%)")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Raw SVI calibration across expiries "
                 "(weighted least squares)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "svi_smiles.png", dpi=160)
    plt.close(fig)

    # 3D implied volatility surface. Between expiries, total variance is
    # interpolated linearly in T, which preserves the absence of calendar
    # arbitrage between calibrated slices.
    k_grid = np.linspace(-0.35, 0.25, 80)
    w_slices = np.array([svi_implied_vol(k_grid, t, p) ** 2 * t
                         for t, p in zip(EXPIRIES, fits)])
    t_fine = np.linspace(EXPIRIES[0], EXPIRIES[-1], 60)
    w_fine = np.array([[np.interp(t, EXPIRIES, w_slices[:, j])
                        for j in range(len(k_grid))] for t in t_fine])
    vol_surface = np.sqrt(w_fine / t_fine[:, None])
    K, T = np.meshgrid(k_grid, t_fine)

    fig = plt.figure(figsize=(9, 6.5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(K, T * 12, vol_surface * 100, cmap="viridis",
                    rstride=1, cstride=1, linewidth=0, antialiased=True)
    ax.set_xlabel("log-moneyness k")
    ax.set_ylabel("maturity (months)")
    ax.set_zlabel("implied vol (%)")
    ax.set_title("Calibrated SVI implied volatility surface")
    ax.view_init(elev=26, azim=-58)
    fig.tight_layout()
    fig.savefig(OUT / "svi_surface.png", dpi=160)
    plt.close(fig)

    calendar_arb = has_calendar_arbitrage(k_grid, EXPIRIES, fits)

    # Parameter table, printed and saved as CSV.
    header = "T(years),a,b,rho,m,sigma,RMSE(bp),butterfly_free"
    lines = [header] + [
        f"{t:.4f},{a:.5f},{b:.5f},{rho:.4f},{m:.4f},{s:.4f},{e:.1f},{ok}"
        for t, a, b, rho, m, s, e, ok in rows
    ]
    (OUT / "svi_params.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nCalendar arbitrage detected: {calendar_arb}")
    print(f"Figures saved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
