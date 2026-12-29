# Draco | Production 8 with Vitral LOS membership, or the original PM1 search.
from pathlib import Path
import csv
import os

# Change only this flag to switch between the two runs.
USE_VITRAL = True                # True = Vitral LOSVD only. False = PM1 with proper motions.
LOCAL_DEBUG = False
RUN_MODE = "ai"

# PM1 settings are ignored when USE_VITRAL is True.
PM_CASE = "free"                 # free, halo, bh5k, bh50k, bh250k, bh1m
PM_REPLICA = 1                   # Increment for a fresh independent search.
FULL_BUDGET = 500                # Total saved full evaluations per case, replica and worker.
PM_REFIT_COMPONENT_TOL = 2.0e-4
PM_REFIT_JOINT_TOL = 1.0e-5
PM_REFIT_STABLE_ITERATIONS = 10

# Lower bound, upper bound, initial deck value in solar masses.
# Equal bounds hold only MBH fixed. The AI still searches v0, r_c and ML.
PM_CASES = {
    "free":   (0.0, 1.0e7, 5.0e3),
    "halo":   (0.0, 0.0, 0.0),
    "bh5k":   (5.0e3, 5.0e3, 5.0e3),
    "bh50k":  (5.0e4, 5.0e4, 5.0e4),
    "bh250k": (2.5e5, 2.5e5, 2.5e5),
    "bh1m":   (1.0e6, 1.0e6, 1.0e6),
}

if type(USE_VITRAL) is not bool:
    raise ValueError("USE_VITRAL must be True or False")

PROPER_MOTION_ENABLED = not USE_VITRAL
OPTIMIZATION_TARGET = "joint" if PROPER_MOTION_ENABLED and RUN_MODE == "ai" else "losvd"
PROPER_MOTION_MODE = "diagnostic" if PROPER_MOTION_ENABLED else "off"
PROFILE_ROOT = Path(__file__).resolve().parent
if not PROFILE_ROOT.exists():
    raise FileNotFoundError(f"PROFILE_ROOT does not exist: {PROFILE_ROOT}")

# Each Slurm array worker writes its own CSV. The controller offsets the seed by worker ID.
_WORKER = os.environ.get("SLURM_ARRAY_TASK_ID")
_WORKER_TAG = "" if _WORKER is None else f"_a{int(_WORKER)}"

def _saved_full_models(path):
    """MAX_RUNS counts new full evaluations, including failed attempts. Ignore the seed row."""
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"status", "proposal_id", "MBH", "optimization_target"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Incomplete PM1 deck header at {path}")
        seen = set()
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Incomplete row in {path} at line {reader.line_num}")
            if row["optimization_target"] != OPTIMIZATION_TARGET:
                raise ValueError(f"Unexpected ranking in {path}")
            if not MBH_MIN <= float(row["MBH"]) <= MBH_MAX:
                raise ValueError(f"Unexpected MBH in {path}")
            if not row["status"].endswith("_full"):
                continue
            pid = float(row["proposal_id"])
            if not pid.is_integer() or pid < 1 or pid in seen:
                raise ValueError(f"Bad full proposal ID in {path}")
            seen.add(pid)
    return len(seen)

if USE_VITRAL:
    # Full Production 8 search. Keep the original seed policy and geometric aperture edges.
    MBH_MIN, MBH_MAX, MBH_START = 0, 1e7, 1.0e6
    MBH_ZERO_FRACTION = 0.0
    MAX_RUNS = 300000
    PLUNGING_RMIN_SCALE = os.environ.get("OSPM_DRACO_PLUNGING_RMIN_SCALE")
    DETERMINISTIC_SUITE = "fixed_mass" if PLUNGING_RMIN_SCALE is None else "plunging_orbits"
    ORBIT_INNER_RMIN_SCALE = 1.0 if PLUNGING_RMIN_SCALE is None else float(PLUNGING_RMIN_SCALE)
    DATA_CSV = PROFILE_ROOT / "Draco_stars_p8_vitral.csv"
    KINEMATIC_BINS_CSV = PROFILE_ROOT / "Draco_losvd_bins_geometric_p8_vitral.csv"
    KARL_OBSERVABLES_CSV = PROFILE_ROOT / "Draco_karl_observables_p8_vitral.csv"
    _RUN_TAG = f"draco_chi2_RoV_production8_vitral{_WORKER_TAG}"
    PRODUCTION_CSV_PATH = PROFILE_ROOT / "default" / f"{_RUN_TAG}.csv"
else:
    if PM_CASE not in PM_CASES:
        raise ValueError(f"Unknown PM_CASE {PM_CASE!r}. Choose from {tuple(PM_CASES)}")
    if type(PM_REPLICA) is not int or PM_REPLICA < 1 or type(FULL_BUDGET) is not int or FULL_BUDGET < 1:
        raise ValueError("PM_REPLICA and FULL_BUDGET must be positive integers")
    MBH_MIN, MBH_MAX, MBH_START = PM_CASES[PM_CASE]
    MBH_ZERO_FRACTION = 0.10 if PM_CASE == "free" else 0.0
    DETERMINISTIC_SUITE = "fixed_mass"
    ORBIT_INNER_RMIN_SCALE = 1.0
    DATA_CSV = PROFILE_ROOT / "Draco_stars.csv"
    KINEMATIC_BINS_CSV = PROFILE_ROOT / "Draco_losvd_bins_geometric.csv"
    KARL_OBSERVABLES_CSV = PROFILE_ROOT / "Draco_karl_observables.csv"
    PM_PREPARED_ROOT = PROFILE_ROOT / "proper_motion" / "prepared"
    _RANK_TAG = (f"c{PM_REFIT_COMPONENT_TOL:g}_j{PM_REFIT_JOINT_TOL:g}_w{PM_REFIT_STABLE_ITERATIONS}_rank_joint"
                 if OPTIMIZATION_TARGET == "joint" else "off_rank_losvd")
    _RUN_TAG = f"draco_chi2_RoV_PM1_{PM_CASE}_r{PM_REPLICA:02d}{_WORKER_TAG}"
    PRODUCTION_CSV_PATH = PROFILE_ROOT / "default" / f"{_RUN_TAG}_{_RANK_TAG}.csv"
    SAVED_FULL = 0 if LOCAL_DEBUG else _saved_full_models(PRODUCTION_CSV_PATH)
    # Fresh launches share a seed across masses. On resume avoid replaying the initial draws.
    _RUN_SEED = (123456789 + 1000003 * (PM_REPLICA - 1) + 10007 * SAVED_FULL) % 4000000000
    MAX_RUNS = 1 if LOCAL_DEBUG else max(0, FULL_BUDGET - SAVED_FULL)

INITIAL_THETA = [35.87910717666423, 712.6, MBH_START, 3.355077]
FIXED_THETA = INITIAL_THETA.copy() if LOCAL_DEBUG else None
MANUAL_RUN_ID = "_".join(str(float(x)) for x in INITIAL_THETA)
if USE_VITRAL:
    MANUAL_CSV_PATH = PROFILE_ROOT / "default" / "geometric_tests" / f"{_RUN_TAG}_fixed_{MANUAL_RUN_ID}.csv"
else:
    MANUAL_CSV_PATH = PROFILE_ROOT / "default" / "geometric_tests" / f"{_RUN_TAG}_fixed_{MANUAL_RUN_ID}_{_RANK_TAG}.csv"

V_SYS_KMS = -291.68214888089926
LOSVD_SELECTION_VMIN_HELIO_KMS = -330.0
LOSVD_SELECTION_VMAX_HELIO_KMS = -250.0
LOSVD_VMIN_KMS = LOSVD_SELECTION_VMIN_HELIO_KMS - V_SYS_KMS
LOSVD_VMAX_KMS = LOSVD_SELECTION_VMAX_HELIO_KMS - V_SYS_KMS
LOSVD_NVBIN = 21
VELOCITY_EDGES_MPS = [1.0e3 * (LOSVD_VMIN_KMS + i * (LOSVD_VMAX_KMS - LOSVD_VMIN_KMS) / LOSVD_NVBIN) for i in range(LOSVD_NVBIN + 1)]

CONFIG = {
    "LOCAL_DEBUG": LOCAL_DEBUG,
    "FIXED_THETA": FIXED_THETA,
    "RUN_MODE" : RUN_MODE,
    "DETERMINISTIC_SUITE": DETERMINISTIC_SUITE,
    "ORBIT_INNER_RMIN_SCALE": ORBIT_INNER_RMIN_SCALE,
    "HALO_TYPE": "nonsingular_isothermal",
    "HALO_PARAMETERIZATION": "v0_rc",
    "PARAMETER_NAMES": ["v0", "r_c", "MBH", "ML"],
    "INITIAL_THETA": INITIAL_THETA,

    "THETA_BOUNDS": [
        (0.0, 400.0),
        (5.0, 25000.0),
        (MBH_MIN, MBH_MAX),
        (0.1, 6.0),
    ],

    "HALO_CONSTRAINTS": {
        "enabled": True,
        "mass_radius_pc": 900.0,
        "mass_max_msun": 1.99e8,
        "effective_slope_rmin_pc": 42.0,
        "effective_slope_rmax_pc": 297.0,
        "effective_slope_max": 0.0,
    },
    "ENCLOSED_MASS_CONSTRAINTS": {
        "enabled": True,
        "mass_radius_pc": 900.0,
        "mass_min_msun": 9.42e7,
        "mass_max_msun": 1.95e8,
    },
    "RA0_DEG": 260.0517,
    "DEC0_DEG": 57.9153,
    "DISTANCE_PC": 76000.0,
    "PA_DEG": 90.0,
    "AXIS_RATIO_Q": 0.69,
    "R_HALF_LIGHT_PC": 221.0,
    "R_MAX_STARS_PC": 1500.0,
    "INCLINATION_DEG": 78.0,
    "V_SYS_KMS": V_SYS_KMS,
    "TRACER_CONSTRAINT_MODE": "density_3d",
    "STELLAR_MODEL": {
        "type": "karl_light_grid",
        "grid_csv": str(PROFILE_ROOT / "Draco_stellar_force_grid.csv"),
        "tracer_grid_csv": str(PROFILE_ROOT / "Draco_tracer_density_3d.csv"),
        "Ltot": 2.7e5,
        "geometry": "axisymmetric_density_grid",
        "q_axis_ratio": 0.69,
        "R_cyl_col": "R_cyl_pc",
        "z_col": "z_pc",
        "nu_col": "nu_Lsun_pc3",
        "volume_col": "cell_volume_pc3",
        "luminosity_col": "cell_luminosity_Lsun",
        "force_softening_pc": 0.2,
        "force_nR": 96,
        "force_nZ": 96,
        "force_nphi": 32,
        "source": "Odenkirchen2001",
    },
    "DATA_PREP": {
        "surface_brightness": {
            "input_csv": str(PROFILE_ROOT / "Draco_surface_brightness_source.csv"),
            "input_type": "surface_density_annuli",
            "source": "Odenkirchen_et_al_2001_Table_3",
            "preferred_profile": "S2",
            "radius_type": "elliptical_major_axis",
            "background": 0.0760,
            "background_err": 0.0014,
            "radius_units": "arcmin",
            "rin_col": "rin_arcmin",
            "rout_col": "rout_arcmin",
            "rmid_col": "rmid_arcmin",
            "sigma_col": "Sigma_table3_arcmin2",
            "sigma_err_col": "Sigma_table3_err_arcmin2",
        },
        "losvd_bins": {
            "mode": "min_count",
            "min_stars": 20,
            "drop_partial": False,
        },
        "abel_smoothing_target": 9.0,
        "abel_outer_transition_sigma": 5.0,
        "abel_outer_tail_points": 6,
    },
    "STAR_R_COL": "r_pc",
    "STAR_V_COL": "vlos",
    "STAR_VERR_COL": "vlos_err",
    "RA_COL": "ra",
    "DEC_COL": "dec",
    "VLOS_COL": "vlos",
    "SURFACE_BRIGHTNESS_CSV": str(PROFILE_ROOT / "Draco_surface_brightness.csv"),
    "KINEMATIC_BINS_CSV": str(KINEMATIC_BINS_CSV),
    "DATA_CSV": str(DATA_CSV),
    "OPTIMIZATION_TARGET": OPTIMIZATION_TARGET,
    "PROPER_MOTION_ENABLED": PROPER_MOTION_ENABLED,
    "PROPER_MOTION_MODE": PROPER_MOTION_MODE,
    "LOSVD_TARGET_MODE": "resolved_stars",
    "LOSVD_FIT_STATISTIC": "legacy_chi2",
    "LOSVD_CONDITIONING": "none",
    "LOSVD_CIRCULAR_PHOTOMETRY": True,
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
        "velocity_grid_mode": "data_range",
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
    "MBH_ZERO_FRACTION": MBH_ZERO_FRACTION,
    "ALT_TRIGGER_DELTA_CHI2": -1.0,
    "MAX_RUNS": MAX_RUNS,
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

if not USE_VITRAL:
    CONFIG["DATA_PREP"]["proper_motion"] = {
        "format": "vitral_hst_relative",
        "input_dat": str(PROFILE_ROOT / "proper_motion" / "Vitral2024" / "DRACO_STARS.dat"),
        "bins_per_field": [4, 1],
        "expected_counts": [49, 75, 101, 105, 34],
    }
    CONFIG.update({
        "RANDOM_SEED": _RUN_SEED,
        "PM_REFIT_COMPONENT_TOL": PM_REFIT_COMPONENT_TOL,
        "PM_REFIT_JOINT_TOL": PM_REFIT_JOINT_TOL,
        "PM_REFIT_STABLE_ITERATIONS": PM_REFIT_STABLE_ITERATIONS,
        "PROPER_MOTION_TARGET_MODE": "aperture_dispersion",
        "PROPER_MOTION_STARS_CSV": str(PM_PREPARED_ROOT / "Draco_Vitral_PM_stars_binned.csv"),
        "PROPER_MOTION_APERTURES_CSV": str(PM_PREPARED_ROOT / "Draco_Vitral_PM_apertures.csv"),
        "PROPER_MOTION_TARGETS_CSV": str(PM_PREPARED_ROOT / "Draco_Vitral_PM_aperture_targets.csv"),
    })

if __name__ == "__main__":
    if USE_VITRAL:
        print("Draco Vitral | Production 8 | LOSVD only")
    else:
        print("Draco PM1", PM_CASE, "replica", PM_REPLICA, "saved", SAVED_FULL)
    for key in ("RUN_MODE", "INITIAL_THETA", "FIXED_THETA", "THETA_BOUNDS", "MBH_ZERO_FRACTION",
                "PROPER_MOTION_ENABLED", "PROPER_MOTION_MODE", "OPTIMIZATION_TARGET", "DATA_CSV",
                "KINEMATIC_BINS_CSV", "PM_REFIT_COMPONENT_TOL", "PM_REFIT_JOINT_TOL",
                "PM_REFIT_STABLE_ITERATIONS", "MAX_RUNS", "CSV_PATH"):
        if key in CONFIG:
            print(f"{key} = {CONFIG[key]}")
