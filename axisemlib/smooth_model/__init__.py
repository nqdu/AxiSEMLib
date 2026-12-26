"""Generate smoothed radial models for the AxiSEM mesher."""

from pathlib import Path

import numpy as np

from .smooth import smooth_pde
from .sem_mesh import sample_model_on_mesh


def _native_q_profile(locations, smoothed, native_q):
    """Keep both element endpoints at Q jumps, with identical elastic values."""
    nspec, ngll = native_q.shape[:2]
    # Neighboring SEM elements share a global node at their common endpoint.
    indices = (np.arange(nspec)[:, None] * (ngll - 1) + np.arange(ngll)).ravel()
    q = native_q.reshape(-1, 2)
    keep = np.r_[True, (np.diff(indices) != 0) | np.any(np.diff(q, axis=0) != 0, axis=1)]
    indices = indices[keep]
    return locations[indices], np.column_stack((smoothed[indices, :3], q[keep]))


def generate_model(
    model_name: str = "prem",
    sigma_km: float = 5.0,
    ngll: int = 5,
    element_size_km: float = 1.0,
    output_dir: Path = Path("."),
    plot: bool = True,
    with_attenuation: bool = False,
    smooth_attenuation: bool = False,
) -> tuple[Path, Path]:
    """Smooth a 1D model and write its AxiSEM and depth-profile files.

    With attenuation, retain native Q jumps and append qka/qmu to the profile.
    smooth_attenuation implies with_attenuation and smooths mantle inverse Q
    using the elastic smoothing width. Core Q remains native in both modes.
    """
    if model_name not in ("prem", "ak135"):
        raise ValueError("model_name must be 'prem' or 'ak135'")
    if sigma_km <= 0 or element_size_km <= 0 or ngll < 2:
        raise ValueError("sigma_km and element_size_km must be positive; ngll must be at least 2")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with_attenuation = with_attenuation or smooth_attenuation
    fields = ("vp", "vs", "rho")
    if smooth_attenuation:
        fields += ("qka", "qmu")
    model, depths, locations, smoothed, core = smooth_pde(
        ngll, sigma_km, fields, model_name, element_size_km,
        inverse_fields=("qka", "qmu") if smooth_attenuation else (),
    )
    output_locations, output_values = locations, smoothed
    if with_attenuation:
        from .model import ak135_core_string, prem_core_string

        native_q = sample_model_on_mesh(depths, ("qka", "qmu"), model_name)
        if not smooth_attenuation:
            output_locations, output_values = _native_q_profile(locations, smoothed, native_q)
        core_func = prem_core_string if model_name == "prem" else ak135_core_string
        core = core_func(with_attenuation=True)

    external_path = output_dir / f"{model_name}.smooth.bm"
    profile_path = output_dir / f"{model_name}.txt"
    with external_path.open("w") as stream:
        stream.write(f"NAME {model_name}_smooth\n")
        stream.write("ANELASTIC       T\nANISOTROPIC     T\nUNITS           m\n")
        stream.write(
            "COLUMNS       radius      rho      vpv      vsv      qka      qmu      vph      vsh      eta\n"
        )
        for depth, values in zip(output_locations[:, 0], output_values):
            vp, vs, rho = values[:3]
            qka, qmu = values[3:] if with_attenuation else (9999.0, 9999.0)
            radius = 1000.0 * (6371.0 - depth)
            stream.write(
                f"\t {radius:f} {rho:f} {vp:f} {vs:f} {qka:f} {qmu:f} "
                f"{vp:f} {vs:f} 1.000000\n"
            )
        stream.write(core)

    with profile_path.open("w") as stream:
        for depth, values in zip(output_locations[:, 0], output_values):
            vp, vs, rho = values[:3]
            attenuation = f"{values[3]:f} {values[4]:f} " if with_attenuation else ""
            stream.write(f"{-depth:f} {vp:f} {vs:f} {rho:f} {attenuation}\n")

    if plot:
        import matplotlib.pyplot as plt

        if with_attenuation:
            fig, (ax, q_ax) = plt.subplots(1, 2, figsize=(12, 14), sharey=True)
        else:
            fig, ax = plt.subplots(figsize=(6, 14))
        ax.plot(smoothed[:, 1] / 1000.0, -locations[:, 0], label="smoothed Vs")
        ax.plot(model[:, :, 1].ravel() / 1000.0, -depths.ravel(), label="original Vs")
        ax.set(xlabel="Vs (km/s)", ylabel="Depth (km)")
        ax.legend()
        if with_attenuation:
            if smooth_attenuation:
                q_ax.plot(smoothed[:, 4], -locations[:, 0], label="smoothed Qmu")
            q_ax.plot(native_q[:, :, 1].ravel(), -depths.ravel(), label="original Qmu")
            q_ax.set(xlabel=r"$Q_\mu$")
            q_ax.legend()
            fig.tight_layout()
        fig.savefig(output_dir / "smooth.jpg")
        plt.close(fig)

    return external_path, profile_path
