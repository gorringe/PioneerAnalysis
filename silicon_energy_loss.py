"""Plot mean collisional stopping power and kinetic energy in silicon.

Requires NumPy and Matplotlib. Run with --show to display the saved figure.
The stopping power is evaluated at the incident momentum and scaled to
100 microns of silicon. It describes mean collisional energy loss, excluding
bremsstrahlung, nuclear interactions, and energy-loss fluctuations.
"""

import argparse
from pathlib import Path

import numpy as np

ELECTRON_MASS_MEV = 0.51099895
MUON_MASS_MEV = 105.6583755
PION_MASS_MEV = 139.57039
BETHE_K = 0.307075  # MeV cm²/mol
SILICON_Z_OVER_A = 14 / 28.0855  # mol/g
SILICON_I_MEV = 173.0e-6
SILICON_AREAL_DENSITY = 2.329 * 0.01  # g/cm² per 100 microns


def density_effect(beta_gamma):
    """Sternheimer parameters from the PDG muon stopping-power table for Si."""
    x = np.log10(beta_gamma)
    x0, x1 = 0.2015, 2.8716
    high = 2 * np.log(10) * x - 4.4355
    intermediate = high + 0.14921 * np.maximum(x1 - x, 0) ** 3.2546
    low = 0.14 * 10 ** (2 * (x - x0))
    return np.where(x < x0, low, np.where(x < x1, intermediate, high))


def kinetic_energy(momentum, mass):
    """Return kinetic energy in MeV for momentum in MeV/c and mass in MeV/c²."""
    return np.hypot(momentum, mass) - mass


def heavy_particle_loss(momentum, mass):
    """Bethe-Bloch mean collisional loss for a singly charged pion or muon."""
    beta_gamma = momentum / mass
    gamma = np.hypot(1, beta_gamma)
    beta_squared = (beta_gamma / gamma) ** 2
    mass_ratio = ELECTRON_MASS_MEV / mass
    max_transfer = (
        2 * ELECTRON_MASS_MEV * beta_gamma**2
        / (1 + 2 * gamma * mass_ratio + mass_ratio**2)
    )
    logarithm = np.log(
        2 * ELECTRON_MASS_MEV * beta_gamma**2 * max_transfer / SILICON_I_MEV**2
    )
    stopping_power = BETHE_K * SILICON_Z_OVER_A / beta_squared * (
        0.5 * (logarithm - density_effect(beta_gamma)) - beta_squared
    )
    return stopping_power * SILICON_AREAL_DENSITY


def electron_loss(momentum):
    """Mean electron collisional loss with the Møller scattering correction."""
    # Geant4 Physics Reference Manual, electron ionization, with T_cut = T/2.
    beta_gamma = momentum / ELECTRON_MASS_MEV
    tau = kinetic_energy(momentum, ELECTRON_MASS_MEV) / ELECTRON_MASS_MEV
    gamma = 1 + tau
    beta_squared = (beta_gamma / gamma) ** 2
    correction = 1 - beta_squared + (tau**2 / 8 - (2 * tau + 1) * np.log(2)) / gamma**2
    logarithm = np.log(
        tau**2 * (tau + 2) / (2 * (SILICON_I_MEV / ELECTRON_MASS_MEV) ** 2)
    )
    stopping_power = BETHE_K * SILICON_Z_OVER_A / (2 * beta_squared) * (
        logarithm + correction - density_effect(beta_gamma)
    )
    return stopping_power * SILICON_AREAL_DENSITY


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=Path("silicon_energy_loss.png"))
    parser.add_argument("--show", action="store_true", help="Also display the figure.")
    args = parser.parse_args()

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    momentum = np.linspace(30, 200, 501)
    particles = (
        ("Charged pion", PION_MASS_MEV, heavy_particle_loss(momentum, PION_MASS_MEV)),
        ("Muon", MUON_MASS_MEV, heavy_particle_loss(momentum, MUON_MASS_MEV)),
        ("Electron", ELECTRON_MASS_MEV, electron_loss(momentum)),
    )

    fig, (loss_ax, energy_ax) = plt.subplots(
        2, 1, figsize=(7.5, 7), sharex=True, constrained_layout=True
    )
    for label, mass, loss in particles:
        (line,) = loss_ax.plot(momentum, loss, label=label, linewidth=2)
        energy_ax.plot(momentum, kinetic_energy(momentum, mass), color=line.get_color(), linewidth=2)

    loss_ax.set_title("Mean collisional energy loss in silicon")
    loss_ax.set_ylabel("Energy loss (MeV per 100 µm)")
    loss_ax.legend()
    energy_ax.set_title("Relativistic kinetic energy")
    energy_ax.set_ylabel("Kinetic energy (MeV)")
    energy_ax.set_xlabel("Momentum (MeV/c)")
    energy_ax.set_xlim(30, 200)
    energy_ax.set_xticks([30, 50, 75, 100, 125, 150, 175, 200])
    for ax in (loss_ax, energy_ax):
        ax.grid(alpha=0.25)

    fig.savefig(args.output, dpi=200)
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
