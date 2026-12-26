"""Command-line interface for the AxiSEMLib workflows."""

import argparse
from pathlib import Path
from collections.abc import Sequence

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="axisemlib", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    merge = commands.add_parser("merge", help="Build AxiSEM boundary_faces.dat")
    merge.add_argument("system", choices=("cube2sph", "cart"))
    merge.add_argument("input_path", type=Path,
                       help="SPECFEM directory or mesh.h5")
    merge.add_argument("output_file", type=Path, help="AxiSEM boundary_faces.dat path")
    merge.add_argument("--utm-zone", type=int, help="UTM zone required for cart input")
    merge.add_argument("--h5", action="store_true",
                       help="read cube2sph faces from a mesh HDF5 file")
    merge.add_argument("--surface", default="discontinuity",
                       help="HDF5 boundary surface name")

    seismogram = commands.add_parser(
        "seismogram", help="Sum and rotate recorded seismograms to NEZ"
    )
    seismogram.add_argument("run_dir", type=Path, help="AxiSEM run directory")
    seismogram.add_argument("--output-dir", type=Path, default=Path("SEISMOGRAMS"))

    coupling = commands.add_parser("coupling", help="Generate SPECFEM coupling files")
    coupling.add_argument("config", type=Path, help="Coupling YAML configuration")

    transpose = commands.add_parser("transpose", help="Transpose NetCDF wavefields")
    transpose.add_argument("size_gb_per_rank", type=float, help="Read buffer size in GiB")
    transpose.add_argument("run_dirs", type=Path, nargs="+", help="AxiSEM run directories")

    model_options = argparse.ArgumentParser(add_help=False)
    model_options.add_argument("--model", choices=("prem", "ak135"), default="prem")
    model_options.add_argument("--sigma-km", type=float, default=5.0)
    model_options.add_argument("--ngll", type=int, default=5)
    model_options.add_argument("--element-size-km", type=float, default=1.0)
    model_options.add_argument("--output-dir", type=Path, default=Path("."))
    model_options.add_argument("--no-plot", action="store_true")
    model_options.add_argument(
        "--with-attenuation", "--with-att", action="store_true",
        help="Include native Qka and Qmu, preserving attenuation discontinuities",
    )
    model_options.add_argument(
        "--smooth-att", action="store_true",
        help="Include attenuation and smooth mantle inverse Q using --sigma-km",
    )
    commands.add_parser(
        "smooth", parents=[model_options], help="Generate a smoothed AxiSEM model"
    )

    fit_sls = commands.add_parser(
        "fit-attenuation", aliases=("fit-sls",),
        help="Fit Q-independent generalized-SLS attenuation coefficients",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    from .fit_sls import add_arguments as add_fit_sls_arguments

    add_fit_sls_arguments(fit_sls)
    fit_sls.set_defaults(_fit_sls_parser=fit_sls)

    prepare = commands.add_parser(
        "prepare", help="Prepare one AxiSEM injection event",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    from .prepare_axisem_injection import add_arguments

    add_arguments(prepare)
    prepare.set_defaults(_prepare_parser=prepare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "merge":
        if args.system == "cart" and args.utm_zone is None:
            parser.error("merge cart requires --utm-zone")
        if args.system != "cart" and args.utm_zone is not None:
            parser.error("--utm-zone applies only to merge cart")
        if args.h5 and args.system != "cube2sph":
            parser.error("--h5 applies only to merge cube2sph")
        from .surface_merge import merge_surfaces

        sources = merge_surfaces(
            args.input_path, args.output_file, args.system, args.utm_zone,
            h5=args.h5, surface=args.surface,
        )
        print(f"Wrote {len(sources)} faces to {args.output_file}")
        return 0

    if args.command == "seismogram":
        from .postprocess_seismograms import process

        process(args.run_dir.resolve(), args.output_dir)
        return 0

    if args.command == "transpose":
        if args.size_gb_per_rank <= 0:
            parser.error("transpose requires a positive size_gb_per_rank")
        from .transpose_fields import main as transpose_fields

        transpose_fields(
            [str(args.size_gb_per_rank), *(str(path) for path in args.run_dirs)]
        )
        return 0

    if args.command == "smooth":
        from .smooth_model import generate_model

        try:
            external, profile = generate_model(
                args.model, args.sigma_km, args.ngll,
                args.element_size_km, args.output_dir, not args.no_plot,
                with_attenuation=args.with_attenuation,
                smooth_attenuation=args.smooth_att,
            )
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Wrote {external} and {profile}")
        return 0

    if args.command in ("fit-attenuation", "fit-sls"):
        from .fit_sls import run_from_args

        return run_from_args(args, args._fit_sls_parser)

    if args.command == "prepare":
        from .prepare_axisem_injection import prepare_inputs

        prepare_inputs(args, args._prepare_parser)
        return 0

    from .run_coupling import main as run_coupling

    return run_coupling(args.config)
