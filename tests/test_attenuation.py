"""Regression tests for solid SLS reconstruction and coefficient exchange."""

from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import axisemlib.fit_sls as fit_sls
from axisemlib.attenuation import (
    SLSModel,
    elastic_stress,
    exact_corrected_coefficients,
    viscoelastic_stress,
)
from axisemlib.cli import main as cli_main
from axisemlib.database import AxiBasicDB


def _model():
    return SLSModel(
        f_min=0.01,
        f_max=1.0,
        f_reference=1.0,
        frequencies=np.array([0.008, 0.08, 0.8]),
        basic_coefficients=np.array([0.8, 0.7, 0.9]),
    )


def test_exact_correction_matches_fitter():
    basic = np.array([0.8, 0.7, 0.9])
    for q in (50.0, 100.0, 500.0):
        expected, _ = fit_sls.correct_tau(basic / q, scheme="exact", kind="modulus")
        np.testing.assert_allclose(exact_corrected_coefficients(basic, q), expected)


def test_axisem_fast_correction_agrees_with_exact_for_large_q():
    # Representative five-solid coefficients used by the CMB attenuation run.
    basic = np.array([
        1.6893894594426293,
        1.1374207844162172,
        0.98722198394199967,
        0.92380465298164061,
        1.4610564725416593,
    ])
    relative_errors = []
    for q in (50.0, 100.0, 500.0):
        # The recursion scheme is the same first-order rule as AxiSEM fast_correct.
        fast, _ = fit_sls.correct_tau(
            basic / q, scheme="recursion", kind="modulus")
        exact = exact_corrected_coefficients(basic, q)
        np.testing.assert_allclose(fast, exact, rtol=2.0e-3, atol=0.0)
        relative_errors.append(np.max(np.abs(fast - exact) / np.abs(exact)))

    # The first-order approximation must converge toward the exact recursion as Q grows.
    assert np.all(np.diff(relative_errors) < 0.0)


def test_viscoelastic_limit_and_hydrostatic_symmetry():
    model = _model()
    nt = 80
    time = np.linspace(0.0, 4.0, nt)
    strain = np.zeros((6, 1, 1, nt))
    strain[0, 0, 0] = np.sin(time)
    strain[1, 0, 0] = np.sin(time)
    strain[2, 0, 0] = np.sin(time)
    shape = (1, 1)
    xmu = np.full(shape, 30.0)
    xlambda = np.full(shape, 40.0)
    unity = np.ones(shape)
    theta = np.zeros(shape)

    elastic = elastic_stress(strain, xlambda, xmu, unity, unity, unity, theta)
    nearly_elastic = viscoelastic_stress(
        strain, xlambda, xmu, unity, unity, unity, theta,
        np.full(shape, 1.0e12), np.full(shape, 1.0e12), model,
        time[1] - time[0],
    )
    np.testing.assert_allclose(nearly_elastic, elastic, rtol=2.0e-10, atol=1.0e-10)

    attenuating = viscoelastic_stress(
        strain, xlambda, xmu, unity, unity, unity, theta,
        np.full(shape, 100.0), np.full(shape, 80.0), model,
        time[1] - time[0],
    )
    np.testing.assert_allclose(attenuating[0], attenuating[1])
    np.testing.assert_allclose(attenuating[1], attenuating[2])
    np.testing.assert_array_equal(attenuating[3:], 0.0)


def test_database_does_not_attenuate_fluid_elements():
    db = AxiBasicDB()
    shape = (1, 1, 1)
    db.xlamda = np.full(shape, 40.0)
    db.xmu = np.zeros(shape)
    db.xxi = np.ones(shape)
    db.xphi = np.ones(shape)
    db.xeta = np.ones(shape)
    db.xqkappa = np.zeros(shape)
    db.xqmu = np.zeros(shape)
    db.is_elastic = np.array([False])
    db.attenuation_enabled = True
    db.sls_model = _model()
    db.dtsamp = 0.1

    strain = np.zeros((6, 1, 1, 4))
    strain[0] = 0.1
    theta = np.zeros((1, 1))
    expected = elastic_stress(
        strain, db.xlamda[0], db.xmu[0], db.xxi[0], db.xphi[0],
        db.xeta[0], theta)
    actual = db._apply_constitutive_law(strain, 0, theta)
    np.testing.assert_array_equal(actual, expected)


def test_axisem_sls_file_contains_required_metadata(tmp_path: Path):
    fit = {
        "kind": "modulus",
        "tau_lin": np.array([0.01, 0.02]),
        "q_target": 50.0,
        "f_p": np.array([0.02, 0.5]),
    }
    output = tmp_path / "external_sls_coefs.dat"
    fit_sls.write_axisem_sls(fit, 0.01, 1.0, 0.25, output)
    text = output.read_text()
    assert "F_MIN 0.01" in text
    assert "F_MAX 1" in text
    assert "NR_LIN_SOLIDS 2" in text
    assert "F_REFERENCE 0.25" in text
    assert "0.02 0.5" in text
    assert "0.5 1" in text


def test_fit_attenuation_cli_dispatches_to_packaged_module():
    with patch("axisemlib.fit_sls.run_from_args", return_value=0) as run:
        result = cli_main([
            "fit-attenuation", "--fmin", "0.01", "--fmax", "1", "--show",
        ])

    assert result == 0
    args, parser = run.call_args.args
    assert args.fmin == 0.01
    assert args.fmax == 1.0
    assert args.N == 5
    assert args.show
    assert parser.prog == "axisemlib fit-attenuation"


def test_database_reads_sls_attributes_and_q(tmp_path: Path):
    filename = tmp_path / "attenuation.nc4"
    with h5py.File(filename, "w") as handle:
        handle.attrs["attenuation_enabled"] = 1
        handle.attrs["sls_f_min_hz"] = 0.01
        handle.attrs["sls_f_max_hz"] = 1.0
        handle.attrs["sls_f_reference_hz"] = 0.5
        handle.attrs["sls_frequency_hz"] = [0.02, 0.5]
        handle.attrs["sls_basic_coefficients"] = [0.7, 0.9]
        mesh = handle.create_group("Mesh")
        mesh["mesh_Qmu"] = np.full((1, 2, 2), 80.0)
        mesh["mesh_Qka"] = np.full((1, 2, 2), 200.0)
        db = AxiBasicDB()
        db._read_attenuation(handle, mesh)

    assert db.attenuation_enabled
    assert db.sls_model.n_sls == 2
    np.testing.assert_array_equal(db.xqmu, 80.0)
    np.testing.assert_array_equal(db.xqkappa, 200.0)
