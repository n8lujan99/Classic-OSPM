# ========================================================================================================================
# OSPM_Config_Center — Carina
# ========================================================================================================================
from pathlib import Path
import os
LOCAL_DEBUG = False
RUN_MODE = "ai"
PLUNGING_RMIN_SCALE = os.environ.get("OSPM_CARINA_PLUNGING_RMIN_SCALE")
DETERMINISTIC_SUITE = "fixed_mass" if PLUNGING_RMIN_SCALE is None else "plunging_orbits"
PROFILE_ROOT = Path(__file__).resolve().parent
if not PROFILE_ROOT.exists():
    raise FileNotFoundError(f"PROFILE_ROOT does not exist: {PROFILE_ROOT}")
KARL_OBSERVABLES_CSV = PROFILE_ROOT / "Carina_karl_observables.csv"

INITIAL_THETA = [45.0, 1800.0, 9.0e5, 1.0]

FIXED_THETA = INITIAL_THETA.copy() if LOCAL_DEBUG else None
MANUAL_RUN_ID = "_".join(str(float(x)) for x in INITIAL_THETA)
MANUAL_CSV_PATH = PROFILE_ROOT / "default" / "geometric_tests" / f"carina_{MANUAL_RUN_ID}.csv"

# CHANGE FOR NEW RUNS
PRODUCTION_CSV_PATH = PROFILE_ROOT / "default" / "carina_chi2_RoV_production1.csv"

V_SYS_KMS = 224.12373774509808
LOSVD_SELECTION_VMIN_HELIO_KMS = 197.0
LOSVD_SELECTION_VMAX_HELIO_KMS = 249.01
LOSVD_VMIN_KMS = LOSVD_SELECTION_VMIN_HELIO_KMS - V_SYS_KMS
LOSVD_VMAX_KMS = LOSVD_SELECTION_VMAX_HELIO_KMS - V_SYS_KMS
LOSVD_NVBIN = 21
VELOCITY_EDGES_MPS = [1.0e3 * (LOSVD_VMIN_KMS + i * (LOSVD_VMAX_KMS - LOSVD_VMIN_KMS) / LOSVD_NVBIN) for i in range(LOSVD_NVBIN + 1)]

CONFIG = {
    "LOCAL_DEBUG": LOCAL_DEBUG,
    "FIXED_THETA": FIXED_THETA,
    "RUN_MODE" : RUN_MODE,
    "DETERMINISTIC_SUITE": DETERMINISTIC_SUITE,
    "ORBIT_INNER_RMIN_SCALE": 1.0 if PLUNGING_RMIN_SCALE is None else float(PLUNGING_RMIN_SCALE),
    "HALO_TYPE": "nonsingular_isothermal",
    "HALO_PARAMETERIZATION": "v0_rc",
    "PARAMETER_NAMES": ["v0", "r_c", "MBH", "ML"],
    "INITIAL_THETA": INITIAL_THETA,

    # Original Carina exploration bounds, provisional for production.
    "THETA_BOUNDS": [
        (0.0, 200.0),
        (1.0, 5000.0),
        (0.0, 5.0e6),
        (0.2, 20.0),
    ],
    "HALO_CONSTRAINTS": {"enabled": False},
    "ENCLOSED_MASS_CONSTRAINTS": {"enabled": False},
    "RA0_DEG": 100.4029,
    "DEC0_DEG": -50.9661,
    "DISTANCE_PC": 105000.0,
    "PA_DEG": 60.0,
    "AXIS_RATIO_Q": 1.0,
    "R_HALF_LIGHT_PC": 349.0 * 0.63**0.5,  # Munoz Table 5, circularized
    "R_MAX_STARS_PC": 1100.0,
    "INCLINATION_DEG": 90.0,
    "V_SYS_KMS": V_SYS_KMS,
    "TRACER_CONSTRAINT_MODE": "density_3d",
    "STELLAR_MODEL": {
        "type": "karl_light_grid",
        "grid_csv": str(PROFILE_ROOT / "Carina_stellar_force_grid.csv"),
        "tracer_grid_csv": str(PROFILE_ROOT / "Carina_tracer_density_3d.csv"),
        "Ltot": 10.0**5.706,
        "geometry": "axisymmetric_density_grid",
        "q_axis_ratio": 1.0,
        "R_cyl_col": "R_cyl_pc",
        "z_col": "z_pc",
        "nu_col": "nu_Lsun_pc3",
        "volume_col": "cell_volume_pc3",
        "luminosity_col": "cell_luminosity_Lsun",
        "force_softening_pc": 0.2,
        "force_nR": 96,
        "force_nZ": 96,
        "force_nphi": 32,
        "source": "Munoz2018_Fig7_circularized",
    },
    # Use prepare_carina.py with the previously validated Abel input.
    "DATA_PREP": {
        "surface_brightness": {
            "input_csv": str(PROFILE_ROOT / "Carina_Munoz_SB.csv"),
            "input_type": "surface_density_annuli",
            "source": "Munoz2018_Fig7",
            "preferred_profile": "Carina",
            "radius_type": "circularized",
            "background": 0.0,
            "background_err": 0.0,
            "radius_units": "arcmin",
            "rmid_col": "rm_arcmin",
        },
        "losvd_bins": {"mode": "geometric", "first_outer_pc": 50.0, "n_bins": 10, "last_outer_pc": 1100.0},
        "abel_smoothing_target": 14.0,
        "abel_outer_transition_sigma": 5.0,
        "abel_outer_tail_points": 3,
        "abel_outer_transition_end_pc": 1202.0,
        "abel_csv": str(PROFILE_ROOT / "Carina_Munoz_Abel.csv"),
    },
    "STAR_R_COL": "r_pc",
    "STAR_V_COL": "vlos",
    "STAR_VERR_COL": "vlos_err",
    "RA_COL": "ra",
    "DEC_COL": "dec",
    "VLOS_COL": "vlos",
    "SURFACE_BRIGHTNESS_CSV": str(PROFILE_ROOT / "Carina_Munoz_SB.csv"),
    "KINEMATIC_BINS_CSV": str(PROFILE_ROOT / "Carina_losvd_bins_geometric.csv"),
    "DATA_CSV": str(PROFILE_ROOT / "carina_stars.csv"),
    "LOSVD_TARGET_MODE": "resolved_stars",
    "LOSVD_FIT_STATISTIC": "legacy_chi2",
    "LOSVD_CONDITIONING": "none",
    "LOSVD_CIRCULAR_PHOTOMETRY": False,  # input already circularized,
    "KARL_DELTA_STATISTIC_ITER_TOL": 0.3,
    "KARL_OBSERVABLES_CSV": str(KARL_OBSERVABLES_CSV),
    "NVBIN": LOSVD_NVBIN,
    "VELOCITY_EDGES": VELOCITY_EDGES_MPS,
    "KARL_RESOLVED_KDE_GRID": 17,
    "KARL_RESOLVED_KDE_WIDTH_BINS": 3.0,
    "KARL_RESOLVED_VMIN_KMS": LOSVD_VMIN_KMS,
    "KARL_RESOLVED_VMAX_KMS": LOSVD_VMAX_KMS,
    "KARL_RESOLVED_BOOTSTRAPS": 300,
    "KARL_RESOLVED_ENVELOPE_FLOOR": 0.003,
    "KARL_OBSERVABLES": {
        "output_csv": str(KARL_OBSERVABLES_CSV),
        "surface_brightness_radius_col": "R_pc",
        "surface_brightness_sigma_col": "Sigma",
        "star_velocity_frame": "subtract_systemic",
        "radial_grid_mode": "kinematic_bins",
        "aperture_source": "kinematic_bins",
        "radial_subsample_ratio": 4,
        "nvdat": 20,
        "nvlib": 5,
        "seeing_arcsec": 0.0,
        "nvel": LOSVD_NVBIN,
        "velocity_grid_mode": "fixed_centers",
        "model_vmin_kms": (VELOCITY_EDGES_MPS[0] + VELOCITY_EDGES_MPS[1]) / 2000.0,
        "model_vmax_kms": (VELOCITY_EDGES_MPS[-2] + VELOCITY_EDGES_MPS[-1]) / 2000.0,
        "losvd_center_mode": "systemic",
        "losvd_shape": "gaussian",
    },
    "NORBIT": 11776,
    "ORBIT_RMAX_PC": 5000.0,
    "ORBIT_EXTRA_SHELLS": 24,
    "ORBIT_PROJECTION_NPHI": 8,
    "MAXITER": 4000,
    "MIN_DISTANCE": 1e-6,
    "MAX_DISTANCE": 5e3,
    "POTENTIAL_EXTENT": 10.0,
    "MBH_LOG_FLOOR": 1.0e3,
    "MBH_ZERO_FRACTION": 0.1,
    "ALT_TRIGGER_DELTA_CHI2": -1.0,
    "MAX_RUNS": 300000,
    "EXPLORE_FRACTION": 0.30,
    "BASIN_MIN_PASS": 5000,
    "BATCH_SIZE": 10,
    "MIN_BATCH_SIZE": 10,
    "MAX_BATCH_SIZE": 10,
    "CHUNK_SIZE": 10,
    "CSV_FLUSH_INTERVAL": 10,
    "EVAL_TIMEOUT_S": 1200.0,
    "PEN_SPHERE_STRENGTH": 200,
    "EVAL_VARIANTS": ["full"],
    "CSV_PATH": str(MANUAL_CSV_PATH if LOCAL_DEBUG else PRODUCTION_CSV_PATH),
}

