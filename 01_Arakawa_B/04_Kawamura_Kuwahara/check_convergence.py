"""
********************************************************************************
convergence check
********************************************************************************
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================

def main():
    # path
    path_fig = Path("fig")
    path_fig.mkdir(exist_ok=True)

    # path
    path_dx5e_2 = Path("Re1000_Para_dx5e-02_dt5e-04_Cs0.00_tol1e-08/npz/data_it105328.npz")
    path_dx2e_2 = Path("Re1000_Para_dx2e-02_dt5e-04_Cs0.00_tol1e-08/npz/data_it120617.npz")
    path_dx1e_2 = Path("Re1000_Para_dx1e-02_dt5e-04_Cs0.00_tol1e-08/npz/data_it120182.npz")
    path_dx5e_3 = Path("Re1000_Para_dx5e-03_dt5e-04_Cs0.00_tol1e-08/npz/data_it120170.npz")

    # path for CG results
    path_dx5e_2_cg = Path("Re1000_Para_dx5.00e-02_dt5.00e-04_Cs0.00_CG_tol1.00e-08/npz/data_it105168.npz")
    path_dx2e_2_cg = Path("Re1000_Para_dx2.00e-02_dt5.00e-04_Cs0.00_CG_tol1.00e-08/npz/data_it120346.npz")
    path_dx1e_2_cg = Path("Re1000_Para_dx1.00e-02_dt5.00e-04_Cs0.00_CG_tol1.00e-08/npz/data_it119878.npz")
    # path_dx5e_3_cg = Path("Re1000_Para_dx5e-03_dt5e-04_Cs0.00_CG_tol1e-08/npz/data_it120170.npz")


    # load
    data_dx5e_2 = np.load(path_dx5e_2)
    data_dx2e_2 = np.load(path_dx2e_2)
    data_dx1e_2 = np.load(path_dx1e_2)
    data_dx5e_3 = np.load(path_dx5e_3)

    # load CG results
    data_dx5e_2_cg = np.load(path_dx5e_2_cg)
    data_dx2e_2_cg = np.load(path_dx2e_2_cg)
    data_dx1e_2_cg = np.load(path_dx1e_2_cg)
    # data_dx5e_3_cg = np.load(path_dx5e_3_cg)


    # extract data
    u_dx5e_2 = data_dx5e_2["u"][1:-1, 1:-1, 1:-1]
    z_dx5e_2 = data_dx5e_2["Z"][1:-1, 1:-1, 1:-1]
    Nx_dx5e_2, Ny_dx5e_2, Nz_dx5e_2 = u_dx5e_2.shape

    u_dx2e_2 = data_dx2e_2["u"][1:-1, 1:-1, 1:-1]
    z_dx2e_2 = data_dx2e_2["Z"][1:-1, 1:-1, 1:-1]
    Nx_dx2e_2, Ny_dx2e_2, Nz_dx2e_2 = u_dx2e_2.shape

    u_dx1e_2 = data_dx1e_2["u"][1:-1, 1:-1, 1:-1]
    z_dx1e_2 = data_dx1e_2["Z"][1:-1, 1:-1, 1:-1]
    Nx_dx1e_2, Ny_dx1e_2, Nz_dx1e_2 = u_dx1e_2.shape

    u_dx5e_3 = data_dx5e_3["u"][1:-1, 1:-1, 1:-1]
    z_dx5e_3 = data_dx5e_3["Z"][1:-1, 1:-1, 1:-1]
    Nx_dx5e_3, Ny_dx5e_3, Nz_dx5e_3 = u_dx5e_3.shape


    u_dx5e_2_cg = data_dx5e_2_cg["u"][1:-1, 1:-1, 1:-1]
    z_dx5e_2_cg = data_dx5e_2_cg["Z"][1:-1, 1:-1, 1:-1]
    Nx_dx5e_2_cg, Ny_dx5e_2_cg, Nz_dx5e_2_cg = u_dx5e_2_cg.shape

    u_dx2e_2_cg = data_dx2e_2_cg["u"][1:-1, 1:-1, 1:-1]
    z_dx2e_2_cg = data_dx2e_2_cg["Z"][1:-1, 1:-1, 1:-1]
    Nx_dx2e_2_cg, Ny_dx2e_2_cg, Nz_dx2e_2_cg = u_dx2e_2_cg.shape

    u_dx1e_2_cg = data_dx1e_2_cg["u"][1:-1, 1:-1, 1:-1]
    z_dx1e_2_cg = data_dx1e_2_cg["Z"][1:-1, 1:-1, 1:-1]
    Nx_dx1e_2_cg, Ny_dx1e_2_cg, Nz_dx1e_2_cg = u_dx1e_2_cg.shape

    # u_dx5e_3_cg = data_dx5e_3_cg["u"][1:-1, 1:-1, 1:-1]
    # z_dx5e_3_cg = data_dx5e_3_cg["Z"][1:-1, 1:-1, 1:-1]
    # Nx_dx5e_3_cg, Ny_dx5e_3_cg, Nz_dx5e_3_cg = u_dx5e_3_cg.shape


    # plot
    fig, ax = plt.subplots()

    # ax.plot(u_dx5e_2[Nx_dx5e_2//2, Ny_dx5e_2//2, :], z_dx5e_2[Nx_dx5e_2//2, Ny_dx5e_2//2, :], ls="-", c="tab:gray",  alpha=.8, label=r"$h = 5.0 \times 10^{-2}$")
    ax.plot(u_dx2e_2[Nx_dx2e_2//2, Ny_dx2e_2//2, :], z_dx2e_2[Nx_dx2e_2//2, Ny_dx2e_2//2, :], ls="-", c="tab:blue",  alpha=.8, label=r"$h = 2.0 \times 10^{-2}$")
    ax.plot(u_dx1e_2[Nx_dx1e_2//2, Ny_dx1e_2//2, :], z_dx1e_2[Nx_dx1e_2//2, Ny_dx1e_2//2, :], ls="-", c="tab:green", alpha=.8, label=r"$h = 1.0 \times 10^{-2}$")
    ax.plot(u_dx5e_3[Nx_dx5e_3//2, Ny_dx5e_3//2, :], z_dx5e_3[Nx_dx5e_3//2, Ny_dx5e_3//2, :], ls="-", c="tab:red",   alpha=.8, label=r"$h = 5.0 \times 10^{-3}$")

    # ax.plot(u_dx5e_2_cg[Nx_dx5e_2_cg//2, Ny_dx5e_2_cg//2, :], z_dx5e_2_cg[Nx_dx5e_2_cg//2, Ny_dx5e_2_cg//2, :], ls=":", c="k", alpha=.8, label=r"$h = 5.0 \times 10^{-2}$ (CG)")
    ax.plot(u_dx2e_2_cg[Nx_dx2e_2_cg//2, Ny_dx2e_2_cg//2, :], z_dx2e_2_cg[Nx_dx2e_2_cg//2, Ny_dx2e_2_cg//2, :], ls=":", c="b", alpha=.8, label=r"$h = 2.0 \times 10^{-2}$ (CG)")
    ax.plot(u_dx1e_2_cg[Nx_dx1e_2_cg//2, Ny_dx1e_2_cg//2, :], z_dx1e_2_cg[Nx_dx1e_2_cg//2, Ny_dx1e_2_cg//2, :], ls=":", c="g", alpha=.8, label=r"$h = 1.0 \times 10^{-2}$ (CG)")
    # ax.plot(u_dx5e_3_cg[Nx_dx5e_3_cg//2, Ny_dx5e_3_cg//2, :], z_dx5e_3_cg[Nx_dx5e_3_cg//2, Ny_dx5e_3_cg//2, :], ls=":", c="r", alpha=.8, label=r"$h = 5.0 \times 10^{-3}$ (CG)")

    ax.legend(loc="lower right", ncols=2)
    ax.set(
        xlabel=r"$u$",
        ylabel=r"$z$",
        aspect="equal",
    )

    # inset axes
    x1, x2, y1, y2 = -.2, 0., 0., .2  # subregion of the original image
    axins = ax.inset_axes(
        [.25, .25, .5, .5],
        xlim=(x1, x2),
        ylim=(y1, y2),
        xticklabels=[],
        yticklabels=[]
    )

    axins.plot(u_dx5e_2[Nx_dx5e_2//2, Ny_dx5e_2//2, :], z_dx5e_2[Nx_dx5e_2//2, Ny_dx5e_2//2, :], ls="-", c="tab:gray",  alpha=.8, label=r"$h = 5.0 \times 10^{-2}$")
    axins.plot(u_dx2e_2[Nx_dx2e_2//2, Ny_dx2e_2//2, :], z_dx2e_2[Nx_dx2e_2//2, Ny_dx2e_2//2, :], ls="-", c="tab:blue",  alpha=.8, label=r"$h = 2.0 \times 10^{-2}$")
    axins.plot(u_dx1e_2[Nx_dx1e_2//2, Ny_dx1e_2//2, :], z_dx1e_2[Nx_dx1e_2//2, Ny_dx1e_2//2, :], ls="-", c="tab:green", alpha=.8, label=r"$h = 1.0 \times 10^{-2}$")
    axins.plot(u_dx5e_3[Nx_dx5e_3//2, Ny_dx5e_3//2, :], z_dx5e_3[Nx_dx5e_3//2, Ny_dx5e_3//2, :], ls="-", c="tab:red",   alpha=.8, label=r"$h = 5.0 \times 10^{-3}$")

    axins.plot(u_dx5e_2_cg[Nx_dx5e_2_cg//2, Ny_dx5e_2_cg//2, :], z_dx5e_2_cg[Nx_dx5e_2_cg//2, Ny_dx5e_2_cg//2, :], ls=":", c="k", alpha=.8, label=r"$h = 5.0 \times 10^{-2}$ (CG)")
    axins.plot(u_dx2e_2_cg[Nx_dx2e_2_cg//2, Ny_dx2e_2_cg//2, :], z_dx2e_2_cg[Nx_dx2e_2_cg//2, Ny_dx2e_2_cg//2, :], ls=":", c="b", alpha=.8, label=r"$h = 2.0 \times 10^{-2}$ (CG)")
    axins.plot(u_dx1e_2_cg[Nx_dx1e_2_cg//2, Ny_dx1e_2_cg//2, :], z_dx1e_2_cg[Nx_dx1e_2_cg//2, Ny_dx1e_2_cg//2, :], ls=":", c="g", alpha=.8, label=r"$h = 1.0 \times 10^{-2}$ (CG)")
    # axins.plot(u_dx5e_3_cg[Nx_dx5e_3_cg//2, Ny_dx5e_3_cg//2, :], z_dx5e_3_cg[Nx_dx5e_3_cg//2, Ny_dx5e_3_cg//2, :], ls=":", c="r", alpha=.8, label=r"$h = 5.0 \times 10^{-3}$ (CG)")

    axins.set(
        xticks=np.linspace(x1, x2, 3),
        yticks=np.linspace(y1, y2, 3),
        aspect="equal",
    )
    ax.indicate_inset_zoom(axins, edgecolor="black", alpha=1.)

    fig.tight_layout()
    fig.savefig(path_fig / "fig.png", dpi=300)
    plt.close(fig)

# ==============================================================================

def plot_settings():
    plt.style.use("default")
    # plt.style.use("classic")
    plt.style.use("seaborn-v0_8-talk")   # paper / notebook / talk / poster
    # plt.style.use("seaborn-v0_8-deep")
    plt.rcParams["font.family"] = "STIXGeneral"
    plt.rcParams["mathtext.fontset"] = "cm"   # dejavusans / dejavuserif / cm / stix / stixsans
    plt.rcParams["figure.figsize"] = (7, 5)
    plt.rcParams["figure.autolayout"] = True
    plt.rcParams["axes.grid"] = True
    plt.rcParams["axes.axisbelow"] = True   # background grid
    plt.rcParams["grid.alpha"] = .2
    plt.rcParams["legend.framealpha"] = .8
    plt.rcParams["legend.facecolor"] = "w"
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["xtick.direction"] = "in"   # "in" / "out" / "inout"
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams["xtick.minor.visible"] = True
    plt.rcParams["ytick.minor.visible"] = True
    plt.rcParams["xtick.top"] = True
    plt.rcParams["ytick.right"] = True

# ==============================================================================

if __name__ == "__main__":
    plot_settings()
    main()