import numpy as np 
import os 
from mpi4py import MPI
from argparse import ArgumentParser
from pathlib import Path
import yaml 

def _validate_config(config):
    """
    Validates the injection field configuration including 
    conditional checks for UTM_ZONE and Coupling Methods.
    """
    errors = []
    warnings = []

    # --- 1. Helper for Path Resolution ---
    def resolve_path(path_str):
        if not path_str: return None
        return os.path.abspath(os.path.expanduser(path_str)) + '/'

    # --- 2. Retrieve Key Settings ---
    coupling = config.get('coupling_method', '').lower()
    system = config.get('SPECFEM_SYSTEM', '').lower()

    # --- 3. Path Validation (Conditional) ---
    # Always required
    mandatory_paths = ['AXISEM_DIR']
    if system != 'physics':
        mandatory_paths.append('SPECFEM_DB')
    for key in mandatory_paths:
        abs_path = resolve_path(config.get(key))
        if not abs_path or not os.path.exists(abs_path):
            errors.append(f"Missing required directory for {key}: {config.get(key)}")
        else:
            config[key] = abs_path # Update config with safe absolute path

    # Conditional: SPECFEM_DATA (Only for Equivalent Forces)
    data_raw = config.get('SPECFEM_DATA')
    data_path = resolve_path(data_raw)
    
    if coupling == 'ef':
        if not data_path or not os.path.exists(data_path):
            errors.append(f"[Critical] Coupling is 'ef', but SPECFEM_DATA not found: {data_raw}")

    # --- 4. System & UTM Zone Validation (NEW) ---
    valid_systems = ['cart','cube2sph','physics']
    if system not in valid_systems:
        errors.append(f"Invalid SPECFEM_SYSTEM: '{system}'. Must be {valid_systems}")

    # CONDITIONAL CHECK: UTM_ZONE
    # Only needed if system is Cartesian
    if system == 'cart':
        utm_raw = config.get('UTM_ZONE')
        
        if utm_raw is None:
            errors.append(f"[Critical] SPECFEM_SYSTEM is '{system}', but UTM_ZONE is missing.")
        else:
            try:
                utm_val = int(utm_raw)
                # strict geographic validation: Zones are 1 to 60
                if not (1 <= utm_val <= 60):
                    errors.append(f"UTM_ZONE must be between 1 and 60. Got: {utm_val}")
            except (TypeError, ValueError):
                errors.append(f"UTM_ZONE must be an integer. Got: {utm_raw}")
    
    if coupling not in ['wd', 'ef']:
        errors.append(f"Invalid coupling_method: {config.get('coupling_method')}")
    if system == 'physics' and coupling != 'wd':
        errors.append("SPECFEM_SYSTEM 'physics' supports only coupling_method 'wd'")

    if system == 'physics':
        from .physics_surface import PhysicsBoundaryMesh, resolve_physics_mesh

        mesh_raw = config.get('SPECFEM_DB')
        try:
            mesh_path = resolve_physics_mesh(mesh_raw)
            if not mesh_path.is_file():
                errors.append(f"Physics mesh not found: {mesh_path}")
            else:
                surface = str(config.get('PHYSICS_SURFACE', 'discontinuity'))
                try:
                    with PhysicsBoundaryMesh(mesh_path, surface) as mesh:
                        unsupported = {
                            physics: sum(
                                mesh.face_count(rank, physics)
                                for rank in range(mesh.nprocs)
                            )
                            for physics in ('poro', 'gr')
                        }
                        unsupported = {
                            name: count for name, count in unsupported.items() if count
                        }
                        if unsupported:
                            errors.append(
                                "Physics coupling supports only acoustic and elastic "
                                f"faces; found {unsupported}")
                except (KeyError, ValueError, OSError) as exc:
                    errors.append(str(exc))
        except (TypeError, ValueError):
            errors.append(f"Invalid SPECFEM_DB: {mesh_raw}")

    # check if only_eq_force is exist 
    if 'only_eq_force' not in config:
        config['only_eq_force'] = False

    # Time & Types
    try:
        dt = float(config.get('dt', 0.0))
        nt = int(config.get('nt', 0))
        if dt <= 0 or nt <= 0:
            errors.append("Time parameters (dt, nt) must be positive.")
        if system == 'physics' and nt < 2:
            errors.append("Physics coupling requires nt >= 2 for resampling.")
    except (TypeError, ValueError):
        errors.append("Time parameters must be numeric.")

    # --- 6. Report ---
    if warnings:
        print("\n[!] Warnings:")
        for w in warnings: print(f" - {w}")

    if errors:
        print("\n[X] Configuration Failed:")
        for e in errors: print(f" - {e}")
        raise ValueError("Invalid Configuration")
    

def main(config_file: str | Path | None = None) -> int:
    """Run coupling from a YAML file, with or without the package CLI."""
    if config_file is None:
        parser = ArgumentParser(description="Generate AxiSEM/SPECFEM coupling files")
        parser.add_argument("config", type=Path, help="Coupling YAML configuration")
        config_file = parser.parse_args().config
    
    # MPI init
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    # read config file
    with open(config_file, 'r') as f:
        param = yaml.safe_load(f)

    # sanity check
    validation_error = None
    if rank == 0:
        try:
            _validate_config(param)
        except Exception as exc:
            validation_error = str(exc)
    validation_error = comm.bcast(validation_error, root=0)
    if validation_error is not None:
        raise ValueError(validation_error)

    # create output dir
    if rank ==0 :
        outdir = param['OUTPUT_DIR']
        os.makedirs(outdir,exist_ok=True)
    comm.Barrier()

    # make all path to absolute path
    for key in ['AXISEM_DIR','SPECFEM_DB','SPECFEM_DATA','OUTPUT_DIR']:
        if key in param:
            path = os.path.abspath(os.path.expanduser(param[key]))
            if key == 'SPECFEM_DB' and param['SPECFEM_SYSTEM'].lower() == 'physics':
                param[key] = path
            else:
                param[key] = path + '/'

    # create functions for each coupling method
    coupling_method = param['coupling_method'].lower()
    system = param['SPECFEM_SYSTEM'].lower()
    if coupling_method == 'wd' and system == 'cart':
        from .driver import coupling_cart_stacey
        coupling_cart_stacey(param)
    elif coupling_method == 'wd' and system == 'cube2sph':
        from .driver import coupling_cube2sph
        coupling_cube2sph(param)
    elif coupling_method == 'wd' and system == 'physics':
        from .driver import coupling_physics
        coupling_physics(param)
    elif coupling_method == 'ef' and system == 'cube2sph':
        from .driver import equivalent_force_cube2sph
        equivalent_force_cube2sph(param)
    else:
        if rank ==0 :
            print(f"[X] Coupling method '{coupling_method}' with system '{system}' not implemented.")
        return 1


    # MPI finalize
    MPI.Finalize()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
