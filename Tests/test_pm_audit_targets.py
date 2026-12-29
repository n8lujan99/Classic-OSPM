import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "OSPM" / "Data_Prep"))
from Build_pm_audit_targets import build_targets


class TestPMAuditTargets(unittest.TestCase):
    def setUp(self):
        self.stars = pd.DataFrame({
            "aperture_id": [1]*4 + [2]*4,
            "field_id": [1]*4 + [2]*4,
            "r_pc": [61, 62, 63, 64, 251, 252, 253, 254],
            "sky_pa_deg": [89, 90, 91, 92]*2,
            "v_pm_r_kms": [-4, -2, 2, 4]*2,
            "v_pm_t_kms": [-6, -3, 3, 6]*2,
            "v_pm_r_err_kms": [1.0]*8,
            "v_pm_t_err_kms": [1.0]*8,
        })
        a = np.radians(self.stars.sky_pa_deg)
        self.stars["x_east_pc"] = self.stars.r_pc * np.sin(a)
        self.stars["y_north_pc"] = self.stars.r_pc * np.cos(a)
        self.apertures = pd.DataFrame({
            "aperture_id": [1, 2], "field_id": [1, 2],
            "R_inner_pc": [60, 250], "R_outer_pc": [65, 255],
            "R_mean_pc": [62.5, 252.5], "PA_min_deg": [89, 89],
            "PA_max_deg": [92, 92], "PA_mean_deg": [90.5, 90.5],
            "N_pm": [4, 4],
        })

    def test_intrinsic_dispersion_and_membership(self):
        result = build_targets(self.stars, self.apertures)
        self.assertEqual(result.N_pm.sum(), 8)
        self.assertTrue(np.allclose(result.sigma_pm_r_kms, 3.0, rtol=1e-6))
        self.assertTrue(np.allclose(result.sigma_pm_t_kms, np.sqrt(21.5), rtol=1e-6))
        self.assertTrue((result.sigma_pm_r_err_kms > 0).all())

    def test_wrong_aperture_count(self):
        self.apertures.loc[0, "N_pm"] = 3
        with self.assertRaisesRegex(ValueError, "membership"):
            build_targets(self.stars, self.apertures)

    def test_wrong_sky_coordinates(self):
        self.stars.loc[0, "sky_pa_deg"] = 270
        with self.assertRaisesRegex(ValueError, "position angles"):
            build_targets(self.stars, self.apertures)

    def test_outside_sector(self):
        self.apertures.loc[0, "PA_min_deg"] = 90
        with self.assertRaisesRegex(ValueError, "outside"):
            build_targets(self.stars, self.apertures)


if __name__ == "__main__":
    unittest.main()
