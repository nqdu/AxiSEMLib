"""Regression checks for optional attenuation in radial model generation."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from axisemlib.cli import build_parser, main
from axisemlib.smooth_model import generate_model
from axisemlib.smooth_model import smooth
from axisemlib.smooth_model.model import ak135, prem


class AttenuationTests(unittest.TestCase):
    def test_cli_aliases_and_forwarding(self):
        parser = build_parser()
        self.assertFalse(parser.parse_args(["smooth"]).with_attenuation)
        for flag in ("--with-att", "--with-attenuation"):
            with self.subTest(flag=flag):
                self.assertTrue(parser.parse_args(["smooth", flag]).with_attenuation)
                with patch("axisemlib.smooth_model.generate_model") as generate:
                    generate.return_value = (Path("model.bm"), Path("profile.txt"))
                    with patch("sys.stdout", new_callable=io.StringIO):
                        self.assertEqual(main(["smooth", flag, "--no-plot"]), 0)
                    self.assertTrue(generate.call_args.kwargs["with_attenuation"])
        with patch("axisemlib.smooth_model.generate_model") as generate:
            generate.return_value = (Path("model.bm"), Path("profile.txt"))
            with patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(main(["smooth", "--smooth-att", "--no-plot"]), 0)
            self.assertTrue(generate.call_args.kwargs["smooth_attenuation"])

    def test_inverse_smoothing_averages_inverse_q_at_interface(self):
        q = np.array([[[80.], [80.]], [[600.], [600.]]])
        original_q = q.copy()
        xx = np.array([[0., 1.], [1., 2.]])
        mesh = (q, xx, np.full((2, 2), .5), np.full((2, 2), 2.),
                np.array([[0, 1], [1, 2]]), "")
        with patch.object(smooth, "cp", np), patch.object(smooth, "set_sem_model", return_value=mesh):
            original, _, _, result, _ = smooth.smooth_pde(
                2, .01, ("qmu",), inverse_fields=("qmu",),
            )
        np.testing.assert_array_equal(original, original_q)
        self.assertAlmostEqual(result[1, 0], 2. / (1. / 80. + 1. / 600.))

    def test_q_parameter_aliases(self):
        for model in (prem, ak135):
            with self.subTest(model=model.__name__):
                self.assertEqual(model(6371000, "qmu", 1), 600.)
                self.assertEqual(model(6371000, "Qmu", 1), 600.)
                for name in ("qka", "Qka", "qkappa", "Qkappa"):
                    self.assertEqual(model(6371000, name, 1), 57827.)

    def test_default_output_format(self):
        locations = np.array([[0.]])
        values = np.array([[5800., 3200., 2600.]])
        result = (values[None, ...], locations, locations, values, "# core\n")
        with tempfile.TemporaryDirectory() as directory:
            with patch("axisemlib.smooth_model.smooth_pde", return_value=result):
                external, profile = generate_model(output_dir=Path(directory), plot=False)
            self.assertEqual(profile.read_text(), "-0.000000 5800.000000 3200.000000 2600.000000 \n")
            self.assertEqual(
                external.read_text().splitlines()[-2],
                "\t 6371000.000000 2600.000000 5800.000000 3200.000000 "
                "9999.000000 9999.000000 5800.000000 3200.000000 1.000000",
            )

    def test_generated_models(self):
        # A coarse CPU mesh keeps this a short integration test while retaining
        # shared nodes at Q discontinuities and multiple diffusion steps.
        with tempfile.TemporaryDirectory() as directory, patch.object(smooth, "cp", np):
            root = Path(directory)
            for model in ("prem", "ak135"):
                with self.subTest(model=model):
                    outputs = []
                    for mode in ("none", "native", "smooth"):
                        external, profile = generate_model(
                            model, sigma_km=10., ngll=3, element_size_km=50.,
                            output_dir=root / model / mode, plot=False,
                            with_attenuation=mode == "native",
                            smooth_attenuation=mode == "smooth",
                        )
                        text = external.read_text()
                        # Exclude the five model header lines; np.loadtxt skips
                        # the core discontinuity comments between data rows.
                        rows = np.loadtxt(io.StringIO(text), skiprows=5)
                        outputs.append((rows, np.loadtxt(profile), text))
                    default, native, attenuated = outputs
                    self.assertEqual(default[0].shape[1], 9)
                    self.assertEqual(attenuated[0].shape, default[0].shape)
                    self.assertEqual(default[1].shape[1], 4)
                    self.assertEqual(attenuated[1].shape[1], 6)
                    self.assertEqual(native[1].shape[1], 6)
                    np.testing.assert_array_equal(default[0][:, 4:6], 9999.)
                    np.testing.assert_array_equal(default[1], attenuated[1][:, :4])
                    elastic_columns = [0, 1, 2, 3, 6, 7, 8]
                    np.testing.assert_array_equal(
                        default[0][:, elastic_columns], attenuated[0][:, elastic_columns]
                    )
                    mantle_count = len(attenuated[1])
                    mantle_q = attenuated[0][:mantle_count, 4:6]
                    self.assertTrue(np.isfinite(attenuated[0]).all())
                    self.assertTrue((mantle_q > 0).all())
                    np.testing.assert_allclose(mantle_q[:, 0], 57827., atol=1e-6)
                    # The 143 -> 312 jump is diffused across neighboring nodes.
                    transition = mantle_q[:, 1]
                    self.assertTrue(((transition > 150.) & (transition < 300.)).any())
                    np.testing.assert_array_equal(attenuated[1][:, 4:6], mantle_q)
                    jumps = {
                        "prem": {80.: (600., 80.), 220.: (80., 143.), 670.: (143., 312.)},
                        "ak135": {210.: (600., 143.), 660.: (143., 312.)},
                    }[model]
                    native_profile = native[1]
                    self.assertEqual(len(native_profile), mantle_count + len(jumps))
                    duplicated = np.flatnonzero(np.diff(native_profile[:, 0]) == 0)
                    np.testing.assert_array_equal(-native_profile[duplicated, 0], list(jumps))
                    for index in duplicated:
                        depth = -native_profile[index, 0]
                        np.testing.assert_array_equal(native_profile[index:index + 2, 5], jumps[depth])
                        np.testing.assert_array_equal(native_profile[index, 1:4], native_profile[index + 1, 1:4])
                    # Every native Q row retains its layer value, and each
                    # elastic row matches the default at the same depth.
                    reference_indices = np.searchsorted(-default[1][:, 0], -native_profile[:, 0])
                    np.testing.assert_array_equal(native_profile[:, :4], default[1][reference_indices])
                    self.assertTrue(np.isin(native_profile[:, 5], [80., 143., 312., 600.]).all())
                    np.testing.assert_array_equal(native[0][:len(native_profile), 4:6], native_profile[:, 4:6])
                    for output in (native, attenuated):
                        core_q = output[0][len(output[1]):, 4:6]
                        np.testing.assert_array_equal(core_q[:150], np.tile([57827., 0.], (150, 1)))
                        np.testing.assert_array_equal(core_q[150:], np.tile([1327.7, 84.6], (150, 1)))
                    default_comments = [line for line in default[2].splitlines() if line.startswith("#")]
                    attenuation_comments = [line for line in attenuated[2].splitlines() if line.startswith("#")]
                    self.assertEqual(default_comments, attenuation_comments)


if __name__ == "__main__":
    unittest.main()
