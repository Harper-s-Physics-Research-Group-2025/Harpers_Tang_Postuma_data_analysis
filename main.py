"""
Monolinolein lipid volume vs temperature — Tang (literature) vs ours.
Computes volumetric thermal expansion coefficient for both datasets:
    alpha = (dV/dT) / V_ref   [units: 1/degC]
where dV/dT is the linear-fit slope and V_ref is the mean volume.
"""

import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv


load_dotenv()
FILENAME = os.getenv("FILENAME")

_HERE  = Path(__file__).parent
CSV    = _HERE / FILENAME


# ── thermal expansion ─────────────────────────────────────────────────────────

def thermal_expansion(temp: np.ndarray, vol: np.ndarray) -> dict:
    """
    Fit a line V = m*T + b, then compute:
        alpha = m / V_ref   (volumetric thermal expansion coefficient, 1/degC)
    V_ref is the mean volume over the measured range.
    Returns slope, intercept, V_ref, and alpha.
    """
    slope, intercept = np.polyfit(temp, vol, 1)
    v_ref = vol.mean()
    alpha = slope / v_ref
    return {"slope": slope, "intercept": intercept, "V_ref": v_ref, "alpha": alpha}


# ── load data ─────────────────────────────────────────────────────────────────

def load_data() -> tuple:
    df = pd.read_csv(CSV, header=None)
    temp1 = df.iloc[2:, 1].dropna().astype(float).values
    vol1  = df.iloc[2:, 2].dropna().astype(float).values
    err1  = df.iloc[2:, 3].dropna().astype(float).values
    temp2 = df.iloc[2:, 7].dropna().astype(float).values
    vol2  = df.iloc[2:, 8].dropna().astype(float).values
    return temp1, vol1, err1, temp2, vol2


# ── plot ──────────────────────────────────────────────────────────────────────

def plot(temp1, vol1, err1, tang: dict,
         temp2, vol2, ours: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    # Tang literature
    ax.plot(temp1, vol1, color="steelblue", label="Monolinolein (Tang, literature)")
    ax.fill_between(temp1, vol1 - err1, vol1 + err1, alpha=0.3, color="steelblue")
    x_tang = np.linspace(temp1.min(), temp1.max(), 200)
    ax.plot(x_tang, tang["slope"] * x_tang + tang["intercept"],
            color="steelblue", linestyle="--", alpha=0.6)

    # Ours
    ax.scatter(temp2, vol2, color="tomato", zorder=3, label="Monolinolein (ours)")
    x_ours = np.linspace(temp2.min(), temp2.max(), 200)
    ax.plot(x_ours, ours["slope"] * x_ours + ours["intercept"],
            color="tomato", linestyle="--")

    # Annotate alpha values
    ax.text(0.03, 0.96,
            f"Tang:  α = {tang['alpha']:.4e} °C⁻¹\n"
            f"Ours:  α = {ours['alpha']:.4e} °C⁻¹",
            transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Volume (Å³)")
    ax.set_title("Monolinolein Lipid Volume vs Temperature")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = _HERE / "plot.png"
    plt.savefig(out, dpi=150)
    plt.show()
    print(f"Plot saved -> {out}")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    temp1, vol1, err1, temp2, vol2 = load_data()

    tang = thermal_expansion(temp1, vol1)
    ours = thermal_expansion(temp2, vol2)

    print("── Tang (literature) ────────────────────────────")
    print(f"  dV/dT  = {tang['slope']:.4f} Å³/°C")
    print(f"  V_ref  = {tang['V_ref']:.2f} Å³  (mean over {temp1.min():.0f}–{temp1.max():.0f} °C)")
    print(f"  alpha  = {tang['alpha']:.4e} °C⁻¹")
    print()
    print("── Ours ─────────────────────────────────────────")
    print(f"  dV/dT  = {ours['slope']:.4f} Å³/°C")
    print(f"  V_ref  = {ours['V_ref']:.2f} Å³  (mean over {temp2.min():.1f}–{temp2.max():.1f} °C)")
    print(f"  alpha  = {ours['alpha']:.4e} °C⁻¹")

    plot(temp1, vol1, err1, tang, temp2, vol2, ours)