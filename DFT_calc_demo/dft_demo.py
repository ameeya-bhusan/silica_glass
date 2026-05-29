#!/usr/bin/env python3
# =============================================================================
#  DFT CAPABILITY DEMO (with SAVED OUTPUTS)
#
#  Computes real PBE-DFT energies + forces (PySCF) on the molecular analogs of
#  the SiOC mixed tetrahedra, and SAVES the results as a genuine mini reference
#  dataset in the format an MLIP actually trains on:
#     - sioc_dft_reference.xyz   extended-XYZ: structure + energy + forces per
#                                config (the exact format MACE/NequIP read)
#     - sioc_dft_summary.json    human-readable energies / max-forces
#     - sioc_dft_forces.png      figure of the DFT forces (what MLIPs learn)
#
#  Units are converted to eV and eV/Angstrom -- the ML-potential convention.
#  Self-contained.  Install:  pip install pyscf geometric ase matplotlib
# =============================================================================
import numpy as np, json
from pyscf import gto, dft
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

HA2EV    = 27.211386245988
BOHR2ANG = 0.529177210903
F_CONV   = HA2EV / BOHR2ANG          # Hartree/Bohr -> eV/Angstrom
BASIS, XC = "6-31g*", "PBE"

MOTIFS = {
    "SiO4":  "Si 0 0 0; O 1.63 0 0; O -0.54 1.54 0; O -0.54 -0.77 1.33; "
             "O -0.54 -0.77 -1.33; H 2.0 0.3 0; H -0.9 2.0 0; "
             "H -0.9 -1.2 1.7; H -0.9 -1.2 -1.7",
    "SiO3C": "Si 0 0 0; C 1.87 0 0; O -0.62 1.77 0; O -0.62 -0.88 1.53; "
             "O -0.62 -0.88 -1.53; H 2.3 0.5 0.8; H 2.3 0.5 -0.8; H 2.3 -1.0 0; "
             "H -1.0 2.3 0; H -1.0 -1.3 2.0; H -1.0 -1.3 -2.0",
    "SiC4":  "Si 0 0 0; C 1.87 0 0; C -0.62 1.77 0; C -0.62 -0.88 1.53; "
             "C -0.62 -0.88 -1.53; H 2.3 0.5 0.8; H 2.3 0.5 -0.8; H 2.3 -1.0 0; "
             "H -1.0 2.3 0.8; H -1.0 2.3 -0.8; H -0.2 2.3 0; H -1.0 -0.3 2.0; "
             "H -1.0 -1.5 1.5; H 0.0 -1.0 2.3; H -1.0 -0.3 -2.0; "
             "H -1.0 -1.5 -1.5; H 0.0 -1.0 -2.3",
}
DO_RELAX = True                      # set False to skip (avoids needing geometric)

def dft_point(geom):
    mol = gto.M(atom=geom, basis=BASIS, verbose=0)
    mf = dft.RKS(mol); mf.xc = XC
    e = mf.kernel()
    f = -mf.nuc_grad_method().kernel()
    return mol, e, f

def to_atoms(mol, e_ha, f_ha_bohr, label):
    syms = [mol.atom_symbol(i) for i in range(mol.natm)]
    pos = mol.atom_coords() * BOHR2ANG
    a = Atoms(symbols=syms, positions=pos)
    a.info['label'] = label
    a.calc = SinglePointCalculator(a, energy=e_ha*HA2EV, forces=f_ha_bohr*F_CONV)
    return a

def main():
    print(f"DFT: {XC}/{BASIS} (PySCF)\n")
    configs, summary = [], []
    for name, geom in MOTIFS.items():
        mol, e, f = dft_point(geom)
        fmax = float(np.abs(f*F_CONV).max())
        configs.append(to_atoms(mol, e, f, name))
        summary.append({"motif": name, "energy_eV": e*HA2EV,
                        "max_force_eV_per_A": fmax})
        print(f"  {name:6s}: E = {e*HA2EV:12.2f} eV   max|F| = {fmax:7.2f} eV/A")

    if DO_RELAX:
        from pyscf.geomopt.geometric_solver import optimize
        mol = gto.M(atom=MOTIFS["SiO3C"], basis=BASIS, verbose=0)
        mf = dft.RKS(mol); mf.xc = XC
        mol_eq = optimize(mf, maxsteps=50)
        mf2 = dft.RKS(mol_eq); mf2.xc = XC; e = mf2.kernel()
        f = -mf2.nuc_grad_method().kernel()
        configs.append(to_atoms(mol_eq, e, f, "SiO3C_relaxed"))
        p = mol_eq.atom_coords() * BOHR2ANG
        print(f"\n  SiO3C relaxed: E = {e*HA2EV:.2f} eV, "
              f"max|F| = {np.abs(f*F_CONV).max():.3f} eV/A")
        print(f"    Si-C = {np.linalg.norm(p[1]-p[0]):.3f} A, "
              f"Si-O = {np.linalg.norm(p[2]-p[0]):.3f} A")

    write("sioc_dft_reference.xyz", configs, format="extxyz")
    json.dump(summary, open("sioc_dft_summary.json", "w"), indent=2)
    print("\n[save] sioc_dft_reference.xyz (MLIP dataset), sioc_dft_summary.json")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"monospace","figure.facecolor":"#0d1117",
        "axes.facecolor":"#0d1117","axes.edgecolor":"#8b949e",
        "axes.labelcolor":"#e6edf3","xtick.color":"#8b949e",
        "ytick.color":"#8b949e","text.color":"#e6edf3","axes.grid":True,
        "grid.color":"#21262d"})
    fig, ax = plt.subplots(figsize=(7,4), dpi=200)
    ax.bar([s["motif"] for s in summary],
           [s["max_force_eV_per_A"] for s in summary],
           color=["#58a6ff","#f778ba","#3fb950"])
    ax.set_ylabel("max |force|  (eV/A)")
    ax.set_title("DFT forces on SiOC building blocks -- MLIP reference data")
    fig.tight_layout()
    fig.savefig("sioc_dft_forces.png", facecolor=fig.get_facecolor())
    print("[save] sioc_dft_forces.png")

if __name__ == "__main__":
    main()
