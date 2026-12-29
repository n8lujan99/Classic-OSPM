# OSPM_Deterministic.py
#
# Deterministic OSPM model-suite runner.
#
# This path intentionally bypasses the AI proposal system.
# The model suite is defined directly in this file for now.
#
# Legacy experiment: Draco BH basin 1. (Still selectable.)
#   v0 / r_c = 0.035 -> 0.055 km/s/pc, 5 points
#   r_c      = 500 -> 3500 pc, 8 points
#   MBH      = 0 -> 4e5 Msun, 10 points
#   M/L      = 0.1 -> 6.0, 5 points
#   v0      <= 160 km/s
#
# Total:
#   1850 grid models + 1 production2 reference model = 1851 models.
#   Separate output from the live RoV production2 daemon.
#
# Parallelism remains inside the existing Julia batch scheduler.

import os
import time

import numpy as np
import pandas as pd

from OSPM.Physics import OSPM_Physics as P


# =============================================================================
# DETERMINISTIC SUITE DEFINITION
# =============================================================================

HALO_RATIO_VALUES = [0.035, 0.040, 0.045, 0.050, 0.055]
RC_VALUES = [500, 750, 1000, 1500, 2000, 2500, 3000, 3500]
MBH_VALUES = [0.0, 1.0e4, 2.5e4, 5.0e4, 7.5e4, 1.0e5, 1.5e5, 2.0e5, 3.0e5, 4.0e5]
ML_VALUES = [0.1, 2.0, 4.0, 5.0, 6.0]
V0_MAX = 160.0

# Production2 best halo-only model, at the precision reported by the plot.
REFERENCE_THETA = (128.614487, 2841.99179, 0.0, 3.88982)

OUTPUT_CSV_NAME = "draco_deterministic_bh_basin_1.csv"
FIXED_MASS_CSV_NAME = "draco_chi2_RoV_production6_fixed_mass.csv"
PLUNGING_CSV_STEM = "draco_plunging_orbits_rmin"
PLUNGING_RC_PC = 712.6
PLUNGING_ML = 3.355077
FIXED_MASS_RADIUS_PC = 787.55163551
FIXED_MASS_MSUN = 129609526.238633
FIXED_MASS_RC_VALUES = [100.0, 200.0, 350.0, 500.0, 600.0, 675.0, 712.6]
FIXED_MASS_MBH_VALUES = [0.0, 1.0e4, 5.0e4, 1.0e5, 2.5e5, 5.0e5, 1.0e6, 2.0e6]
FIXED_MASS_ML_VALUES = [0.1, 1.0, 2.0, 2.8, 3.355077, 4.5, 6.0]
G_PC_KMS2_MSUN = 4.30091e-3


def _suite_name(config):
    suite = str((config or {}).get("DETERMINISTIC_SUITE", "bh_basin_1")).strip().lower()
    if suite not in ("bh_basin_1", "fixed_mass", "plunging_orbits"):
        raise ValueError(f"Unknown DETERMINISTIC_SUITE={suite!r}")
    return suite


# =============================================================================
# JULIA RESULT CONTRACT
# =============================================================================

# These names follow the current evaluate_batch_theta result ordering.
# If Julia later appends more diagnostics, they are retained automatically
# as julia_result_N columns rather than discarded.
JULIA_RESULT_NAMES = [
    "julia_status_code",
    "fit_statistic_value",
    "chi2_inner",
    "chi2_outer",
    "delta_fit_statistic_iteration",
    "max_light_relative_residual",
    "max_light_sigma_residual",
    "light_constraint_ok",
    "solver_converged",
    "solver_iterations",
    "solver_failure_reason",
    "N_inner",
    "N_outer",
    "N_nonzero_weights",
    "effective_N_orbits",
    "max_weight_fraction",
    "coverage_status",
    "coverage_issue_region",
    "coverage_issue_axis",
    "coverage_issue_shell_bands",
    "coverage_reasons",
    "coverage_fraction",
    "coverage_attempted_fraction",
    "coverage_success_fraction",
    "coverage_shell_min",
    "coverage_lfrac_min",
    "coverage_theta_min",
    "coverage_shell_gap",
    "coverage_lfrac_gap",
    "coverage_theta_gap",
    "coverage_joint_holes",
    "coverage_deadline_hit",
    "successful_base_orbits",
    "planned_base_orbits",
    "phase_volume_valid",
    "phase_volume_convention",
    "phase_volume_normalization",
    "phase_volume_launches_recorded",
    "phase_volume_sos_recorded",
    "phase_volume_valid_base_orbits",
    "phase_volume_invalid_recorded_orbits",
    "phase_volume_nested_groups",
    "phase_volume_duplicate_area_clusters",
    "phase_volume_duplicate_area_orbits",
    "raw_phase_volume_min",
    "raw_phase_volume_max",
    "raw_phase_volume_dynamic_range",
    "normalized_phase_volume_min",
    "normalized_phase_volume_max",
    "wphase_min",
    "wphase_max",
    "wphase_dynamic_range",
    "wphase_pair_max_relative_mismatch",
]


# =============================================================================
# HELPERS
# =============================================================================

def _config_option(config, *names, default=None):
    observable_config = config.get("OBSERVABLES", {}) or {}

    for source in (observable_config, config):
        for name in names:
            if name in source and source[name] is not None:
                return source[name]

    return default


def _scalar_at(value, index):
    arr = np.asarray(value).ravel()

    if index >= arr.size:
        raise IndexError(
            f"Julia result array has size {arr.size}, "
            f"cannot read model index {index}"
        )

    out = arr[index]

    if isinstance(out, np.generic):
        out = out.item()

    return out


def _status_from_result(code, score, losvd_fit_statistic):
    code = int(code)
    score = float(score)

    fit = str(losvd_fit_statistic).strip().lower()

    if fit == "multinomial":
        finite_score = np.isfinite(score) and score >= 0.0
    else:
        finite_score = np.isfinite(score) and score > 1.0e-12

    if code == 0:
        return "pass" if finite_score else "numeric_fail"

    return {
        1: "orbit_fail",
        2: "solver_failed",
        3: "physics_exception",
        4: "timeout",
    }.get(code, "unknown_fail")


def _pm_mode(config):
    mode = str(config.get("PROPER_MOTION_MODE", "off")).strip().lower()
    if mode not in ("off", "diagnostic", "joint"):
        raise ValueError("Invalid PROPER_MOTION_MODE")
    return mode


def _pm_metadata(config, mode):
    if mode == "off":
        return None
    import hashlib
    from pathlib import Path

    from OSPM.load_config import pm_refit_settings
    path = Path(config["PROPER_MOTION_TARGETS_CSV"]).expanduser()
    if not path.is_absolute():
        path = Path(P._REPO_ROOT) / path
    path = path.resolve()
    return {
        "proper_motion_mode": mode,
        **pm_refit_settings(config),
        **({"pm_refit_method": "losvd_seed"} if config.get("PROPER_MOTION_ENABLED") is True else {}),
        "pm_target_mode": str(config.get("PROPER_MOTION_TARGET_MODE", "aperture_dispersion")).strip().lower(),
        "pm_targets_csv": str(path),
        "pm_targets_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "pm_pa_deg": float(config["PA_DEG"]),
        "pm_projection_nphi": int(config["ORBIT_PROJECTION_NPHI"]),
        "pm_distance_pc": float(config["DISTANCE_PC"]),
        "pm_inclination_deg": float(config["INCLINATION_DEG"]),
    }


def _output_path(config):
    configured_csv = config.get("CSV_PATH", None)

    if configured_csv is not None:
        output_dir = os.path.dirname(os.path.abspath(str(configured_csv)))
    else:
        output_dir = os.getcwd()

    os.makedirs(output_dir, exist_ok=True)

    suite = _suite_name(config)
    if suite == "plunging_orbits":
        scale = float(config.get("ORBIT_INNER_RMIN_SCALE", 1.0))
        if scale not in (1.0, 0.1, 0.01):
            raise ValueError("Invalid plunging-orbit radius scale")
        scale_tag = {1.0: "1", 0.1: "0p1", 0.01: "0p01"}[scale]
        name = f"{PLUNGING_CSV_STEM}_{scale_tag}.csv"
    else:
        name = FIXED_MASS_CSV_NAME if suite == "fixed_mass" else OUTPUT_CSV_NAME
    mode = _pm_mode(config)
    if mode != "off":
        name = f"{os.path.splitext(name)[0]}_pm_{mode}.csv"
    return os.path.join(output_dir, name)


# =============================================================================
# DRACO BH BASIN MODEL GRID
# =============================================================================

def generate_theta_set(config=None):
    if _suite_name(config) == "fixed_mass":
        return _generate_fixed_mass_set(config)
    if _suite_name(config) == "plunging_orbits":
        return _generate_plunging_set(config)

    models = []
    model_id = 1

    halo_pairs = [
        (float(ratio * rc), float(rc))
        for ratio in HALO_RATIO_VALUES
        for rc in RC_VALUES
        if ratio * rc <= V0_MAX
    ]

    for v0, rc in halo_pairs:
        for MBH in MBH_VALUES:
            for ML in ML_VALUES:
                models.append({
                    "model_id": model_id,
                    "v0": v0,
                    "r_c": rc,
                    "MBH": float(MBH),
                    "ML": float(ML),
                })

                model_id += 1

    v0, rc, MBH, ML = REFERENCE_THETA
    models.append({
        "model_id": model_id,
        "v0": float(v0),
        "r_c": float(rc),
        "MBH": float(MBH),
        "ML": float(ML),
    })

    expected = len(halo_pairs) * len(MBH_VALUES) * len(ML_VALUES) + 1

    if len(models) != expected:
        raise RuntimeError(
            f"Deterministic suite generation failed: "
            f"expected {expected} models, got {len(models)}"
        )

    print(
        "[DETERMINISTIC GRID]"
        f" models={len(models)}"
        f" halo_pairs={len(halo_pairs)}"
        f" v0_max={V0_MAX} km/s"
        f" halo_only={sum(model['MBH'] == 0.0 for model in models)}",
        flush=True,
    )

    print(
        "[DETERMINISTIC GRID]"
        f" v0/r_c={HALO_RATIO_VALUES} km/s/pc"
        f" r_c={RC_VALUES} pc"
        f" MBH={MBH_VALUES} Msun"
        f" ML={ML_VALUES}"
        f" reference_model_id={model_id}",
        flush=True,
    )

    return models


# =============================================================================
# DRACO CONSTANT ENCLOSED DARK MATTER MASS GRID
# =============================================================================

def _fixed_mass_dm(v0, rc, r):
    return v0**2 * r**3 / (G_PC_KMS2_MSUN * (rc**2 + r**2))


def _fixed_mass_preflight(config, models):
    # The deterministic runner bypasses ProposalConstraints in the AI daemon.
    # Match its active Draco v0_rc checks without importing the daemon or torch.
    if config.get("HALO_TYPE") != "nonsingular_isothermal" or config.get("HALO_PARAMETERIZATION") != "v0_rc":
        raise ValueError("Fixed-mass suite requires the nonsingular_isothermal v0_rc halo")
    if list(config.get("PARAMETER_NAMES", [])) != ["v0", "r_c", "MBH", "ML"]:
        raise ValueError("Fixed-mass suite requires theta=[v0, r_c, MBH, ML]")
    obs_cfg = config.get("OBSERVABLES", {}) or {}
    if config.get("HALO_PARAMS") is not None or obs_cfg.get("HALO_PARAMS") is not None:
        raise ValueError("Fixed-mass suite does not support halo parameter overrides")
    if float(_config_option(config, "HALO_Q_AXIS_RATIO", "halo_q_axis_ratio", default=1.0)) != 1.0:
        raise ValueError("Fixed-mass suite requires a spherical halo")
    if config.get("LOCAL_DEBUG") or config.get("FIXED_THETA") is not None:
        raise ValueError("Fixed-mass suite requires LOCAL_DEBUG=False and FIXED_THETA=None")
    halo = config["HALO_CONSTRAINTS"]
    total = config["ENCLOSED_MASS_CONSTRAINTS"]
    if not halo.get("enabled") or not total.get("enabled"):
        raise ValueError("Keep both Production5 mass-constraint blocks enabled")
    bounds = np.asarray(config["THETA_BOUNDS"], dtype=float)
    if bounds.shape != (4, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Invalid THETA_BOUNDS")
    halo_r = float(halo["mass_radius_pc"])
    halo_max = float(halo["mass_max_msun"])
    slope_min_r = float(halo["effective_slope_rmin_pc"])
    slope_max_r = float(halo["effective_slope_rmax_pc"])
    slope_max = float(halo["effective_slope_max"])
    total_r = float(total["mass_radius_pc"])
    total_min = float(total["mass_min_msun"])
    total_max = float(total["mass_max_msun"])
    if not np.isfinite([halo_r, halo_max, slope_min_r, slope_max_r, slope_max, total_r, total_min, total_max]).all() or not (halo_r > 0 and halo_max > 0 and 0 < slope_min_r < slope_max_r and total_r > 0 and 0 <= total_min <= total_max):
        raise ValueError("Invalid fixed-mass constraint settings")

    # Same physical cell-center luminosity quadrature as ProposalConstraints.
    stellar = config["STELLAR_MODEL"]
    if stellar["type"] != "karl_light_grid" or stellar["geometry"] != "axisymmetric_density_grid":
        raise ValueError("Fixed-mass suite requires the Draco axisymmetric stellar grid")
    cols = [stellar["R_cyl_col"], stellar["z_col"], stellar["luminosity_col"]]
    grid = pd.read_csv(stellar["grid_csv"], usecols=cols)
    R, z, luminosity = (grid[col].to_numpy(dtype=float) for col in cols)
    if len(R) == 0 or not np.isfinite([R, z, luminosity]).all() or np.any(R < 0.0) or np.any(luminosity < 0.0):
        raise ValueError("Invalid axisymmetric stellar force grid for enclosed mass")
    grid_total = float(luminosity.sum())
    ltot = float(stellar["Ltot"])
    if not np.isfinite([grid_total, ltot]).all() or grid_total <= 0.0 or ltot <= 0.0:
        raise ValueError("Invalid total luminosity")
    lenc = float(luminosity[np.hypot(R, z) <= total_r].sum())
    print(f"[FIXED MASS LIGHT] grid_Lsun={grid_total:.9g} configured_Ltot={ltot:.9g} enclosed_Lsun={lenc:.9g}", flush=True)
    if not np.isclose(grid_total, ltot, rtol=0.01, atol=0.0):
        print("[FIXED MASS LIGHT WARNING] grid luminosity differs from configured Ltot by more than 1%; verify Julia force normalization", flush=True)

    # Same density-weighted slope and 1025-point trapezoidal quadrature.
    r = np.linspace(slope_min_r, slope_max_r, 1025)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    total_masses = []
    halo_masses = []
    slopes = []
    for model in models:
        theta = np.asarray([model[k] for k in ("v0", "r_c", "MBH", "ML")], dtype=float)
        v0, rc, mbh, ml = theta
        if not np.isfinite(theta).all() or np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]) or v0 <= 0 or rc <= 0 or mbh < 0 or ml < 0:
            raise ValueError(f"Fixed-mass model outside theta bounds: {model}")
        fixed_mass = _fixed_mass_dm(v0, rc, FIXED_MASS_RADIUS_PC)
        dm = _fixed_mass_dm(v0, rc, halo_r)
        x = (r / rc)**2
        rho = (3.0 + x) / (1.0 + x)**2
        slope = float(integrate((2.0*x/(3.0+x) - 4.0*x/(1.0+x))*rho, r) / integrate(rho, r))
        mass_total = _fixed_mass_dm(v0, rc, total_r) + mbh + ml*lenc
        if not np.isclose(fixed_mass, FIXED_MASS_MSUN, rtol=1.0e-12, atol=0.0) or not np.isfinite([dm, slope, mass_total]).all() or dm > halo_max or slope > slope_max or not total_min <= mass_total <= total_max:
            raise ValueError(f"Fixed-mass constraint failure: {model}; DM={dm} slope={slope} total={mass_total}")
        total_masses.append(mass_total)
        halo_masses.append(dm)
        slopes.append(slope)
    print(f"[FIXED MASS PREFLIGHT] PASS models={len(models)} DM_range={min(halo_masses):.9g}..{max(halo_masses):.9g} slope_range={min(slopes):.9g}..{max(slopes):.9g} total_range={min(total_masses):.9g}..{max(total_masses):.9g}", flush=True)


def _generate_fixed_mass_set(config):
    models = []
    r = FIXED_MASS_RADIUS_PC
    for rc in FIXED_MASS_RC_VALUES:
        v0 = float(np.sqrt(G_PC_KMS2_MSUN * FIXED_MASS_MSUN * (rc**2 + r**2) / r**3))
        for MBH in FIXED_MASS_MBH_VALUES:
            for ML in FIXED_MASS_ML_VALUES:
                models.append({"model_id": len(models) + 1, "v0": v0, "r_c": float(rc), "MBH": float(MBH), "ML": float(ML)})
    expected = len(FIXED_MASS_RC_VALUES) * len(FIXED_MASS_MBH_VALUES) * len(FIXED_MASS_ML_VALUES)
    if len(models) != expected or len({(m["v0"], m["r_c"], m["MBH"], m["ML"]) for m in models}) != expected:
        raise RuntimeError("Fixed-mass suite generation failed")
    _fixed_mass_preflight(config, models)
    print(f"[DETERMINISTIC GRID] suite=fixed_mass models={len(models)} halo_only={sum(m['MBH'] == 0.0 for m in models)} radius_pc={r} mass_msun={FIXED_MASS_MSUN}", flush=True)
    return models


def _generate_plunging_set(config):
    if str(config.get("GALAXY", "")).lower() != "draco":
        raise ValueError("The Production6 plunging-orbit suite is Draco-specific")
    scale = float(config.get("ORBIT_INNER_RMIN_SCALE", 1.0))
    if scale not in (1.0, 0.1, 0.01):
        raise ValueError("Invalid plunging-orbit radius scale")
    r = FIXED_MASS_RADIUS_PC
    rc = PLUNGING_RC_PC
    v0 = float(np.sqrt(G_PC_KMS2_MSUN * FIXED_MASS_MSUN * (rc**2 + r**2) / r**3))
    models = [{"model_id": i, "v0": v0, "r_c": rc, "MBH": float(mbh), "ML": PLUNGING_ML} for i, mbh in enumerate(FIXED_MASS_MBH_VALUES, 1)]
    _fixed_mass_preflight(config, models)
    print(f"[DETERMINISTIC GRID] suite=plunging_orbits models={len(models)} radius_scale={scale} v0={v0} rc={rc} ML={PLUNGING_ML}", flush=True)
    return models


# =============================================================================
# RESTART / OUTPUT
# =============================================================================

def _completed_model_ids(output_path, models, pm_metadata=None):
    if not os.path.exists(output_path):
        return set()

    try:
        df = pd.read_csv(output_path)
    except pd.errors.EmptyDataError:
        return set()

    if "pm_refit_stable_iterations" in df and "pm_refit_stable_iterations" not in (pm_metadata or {}):
        raise RuntimeError("Cannot resume a buffered refit deck without its convergence settings")
    if "pm_refit_method" in df and "pm_refit_method" not in (pm_metadata or {}):
        raise RuntimeError("Select a separate PM refit output path")
    if pm_metadata is not None:
        required_pm = set(pm_metadata) | set(P.PM_RESULT_NAMES) | {"chi2", "chi2_losvd", "fit_statistic_value"}
        if not required_pm.issubset(df.columns):
            raise RuntimeError(f"Missing PM columns in existing suite: {output_path}")
        for key, value in pm_metadata.items():
            # Identical targets can be relocated between the workstation and cluster.
            if key == "pm_targets_csv":
                continue
            same = np.allclose(df[key], value, rtol=1e-12, atol=1e-12) if isinstance(value, float) else df[key].eq(value).all()
            if not same:
                raise RuntimeError(f"PM resume mismatch for {key} in {output_path}")

    theta_names = ["v0", "r_c", "MBH", "ML"]
    required = ["model_id"] + theta_names

    if any(name not in df.columns for name in required):
        raise RuntimeError(
            f"Existing deterministic output is missing model IDs or parameters: "
            f"{output_path}"
        )

    expected = {int(model["model_id"]): model for model in models}
    completed = set()

    for row in df[required].itertuples(index=False, name=None):
        raw_id = pd.to_numeric(row[0], errors="coerce")

        if not np.isfinite(raw_id) or raw_id != int(raw_id):
            raise RuntimeError(f"Invalid model_id in existing output: {output_path}")

        model_id = int(raw_id)
        model = expected.get(model_id)
        saved_theta = np.asarray(pd.to_numeric(list(row[1:]), errors="coerce"), dtype=float)

        if model is None or not np.allclose(saved_theta, [model[name] for name in theta_names], rtol=1.0e-12, atol=1.0e-12):
            raise RuntimeError(
                f"Existing deterministic output does not match this grid: "
                f"model_id={model_id}, file={output_path}. "
                "Preserve the existing CSV and use a new output filename."
            )

        if model_id in completed:
            raise RuntimeError(
                f"Duplicate model_id={model_id} in existing output: {output_path}"
            )

        completed.add(model_id)

    return completed


def _append_rows(output_path, rows):
    if not rows:
        return

    frame = pd.DataFrame(rows)

    write_header = not os.path.exists(output_path) or os.path.getsize(output_path) == 0

    if not write_header and ("proper_motion_mode" in frame.columns or "pm_refit_converged" in frame.columns):
        existing = pd.read_csv(output_path, nrows=0).columns
        if not existing.equals(frame.columns):
            raise RuntimeError(f"PM output column order mismatch: {output_path}")

    frame.to_csv(
        output_path,
        mode="a",
        header=write_header,
        index=False,
    )


# =============================================================================
# DETERMINISTIC RUNNER
# =============================================================================

def run_deterministic(config, physics_engine):
    if physics_engine is None:
        raise RuntimeError("physics_engine is required")

    parameter_names = list(config.get("PARAMETER_NAMES", []))

    expected_parameter_names = ["v0", "r_c", "MBH", "ML"]

    if parameter_names != expected_parameter_names:
        raise RuntimeError(
            "Current deterministic suite is specifically defined for "
            f"PARAMETER_NAMES={expected_parameter_names}; "
            f"received {parameter_names}"
        )

    halo_parameterization = str(
        config.get("HALO_PARAMETERIZATION", "")
    ).strip().lower()

    if halo_parameterization != "v0_rc":
        raise RuntimeError(
            "Current deterministic suite requires "
            "HALO_PARAMETERIZATION='v0_rc'"
        )

    obs = getattr(physics_engine, "__wrapped_obs__", None)
    halo_type = getattr(physics_engine, "__halo_type__", None)
    surface_brightness_profile = getattr(
        physics_engine,
        "__surface_brightness_profile__",
        None,
    )

    if obs is None:
        raise RuntimeError(
            "Wrapped physics engine is missing __wrapped_obs__"
        )

    if halo_type is None:
        raise RuntimeError(
            "Wrapped physics engine is missing __halo_type__"
        )

    if surface_brightness_profile is None:
        raise RuntimeError(
            "Wrapped physics engine is missing "
            "__surface_brightness_profile__"
        )
    Norbit = int(getattr(obs, "Norbit"))

    losvd_fit_statistic = str(
        _config_option(
            config,
            "LOSVD_FIT_STATISTIC",
            "losvd_fit_statistic",
            default="legacy_chi2",
        )
    ).strip().lower()

    losvd_conditioning = str(
        _config_option(
            config,
            "LOSVD_CONDITIONING",
            "losvd_conditioning",
            default="vlos_cut",
        )
    ).strip().lower()

    models = generate_theta_set(config)

    batch_size = int(config["CHUNK_SIZE"])
    if batch_size <= 0:
        raise ValueError("CHUNK_SIZE must be positive")

    output_path = _output_path(config)
    pm_mode = _pm_mode(config)
    pm_metadata = _pm_metadata(config, pm_mode)
    completed_ids = _completed_model_ids(output_path, models, pm_metadata)
    result_names = JULIA_RESULT_NAMES
    if pm_metadata is not None:
        result_names = JULIA_RESULT_NAMES + list(P.PM_RESULT_NAMES)
        if config.get("PROPER_MOTION_ENABLED") is True:
            result_names += list(P.PM_REFIT_NAMES)
        score_index = result_names.index("score")

    pending_models = [
        model
        for model in models
        if int(model["model_id"]) not in completed_ids
    ]

    print(
        "[DETERMINISTIC]"
        f" total_models={len(models)}"
        f" already_completed={len(completed_ids)}"
        f" pending={len(pending_models)}"
        f" batch_size={batch_size}",
        flush=True,
    )

    print(
        f"[DETERMINISTIC] output={output_path}",
        flush=True,
    )

    if not pending_models:
        print(
            "[DETERMINISTIC] All requested models are already complete.",
            flush=True,
        )

        return {
            "mode": "deterministic",
            "requested_models": len(models),
            "completed_models": len(models),
            "output_csv": output_path,
        }

    run_id = config.get("RUN_ID", "")
    worker_id = int(config.get("WORKER_ID", 0))

    run_t0 = time.perf_counter()

    for batch_start in range(
        0,
        len(pending_models),
        batch_size,
    ):
        batch_models = pending_models[
            batch_start:batch_start + batch_size
        ]

        theta_rows = np.asarray(
            [
                [
                    model["v0"],
                    model["r_c"],
                    model["MBH"],
                    model["ML"],
                ]
                for model in batch_models
            ],
            dtype=float,
        )

        # evaluate_batch_theta_julia expects:
        #
        #     shape = (4, nbatch)
        #
        theta_matrix = theta_rows.T

        first_model_id = int(batch_models[0]["model_id"])
        last_model_id = int(batch_models[-1]["model_id"])

        print(
            "[DETERMINISTIC BATCH]"
            f" models={first_model_id}-{last_model_id}"
            f" count={len(batch_models)}",
            flush=True,
        )

        batch_t0 = time.perf_counter()

        batch_result = P.evaluate_batch_theta_julia(
            thetas=theta_matrix,
            obs=obs,
            halo_type=halo_type,
            surface_brightness_profile=surface_brightness_profile,
            Norbit=Norbit,
            config=config,
        )

        batch_elapsed = time.perf_counter() - batch_t0

        if not isinstance(batch_result, tuple):
            raise RuntimeError(
                "evaluate_batch_theta_julia did not return a tuple"
            )

        if len(batch_result) < 2:
            raise RuntimeError(
                "evaluate_batch_theta_julia returned fewer than "
                "the required status and fit-statistic arrays"
            )

        if pm_metadata is not None and len(batch_result) != len(result_names):
            raise RuntimeError(f"PM mode {pm_mode} requires {len(result_names)} batch arrays, received {len(batch_result)}")

        for result_index, result_array in enumerate(batch_result):
            arr = np.asarray(result_array).ravel()

            if arr.size != len(batch_models):
                raise RuntimeError(
                    "Julia batch result length mismatch: "
                    f"result_index={result_index} "
                    f"expected={len(batch_models)} "
                    f"received={arr.size}"
                )

        rows = []

        for j, model in enumerate(batch_models):
            code = int(_scalar_at(batch_result[0], j))
            losvd_score = float(_scalar_at(batch_result[1], j))
            score = losvd_score if pm_metadata is None else float(_scalar_at(batch_result[score_index], j))

            status = _status_from_result(
                code,
                score,
                losvd_fit_statistic,
            )

            row = {
                "model_id": int(model["model_id"]),
                "v0": float(model["v0"]),
                "r_c": float(model["r_c"]),
                "MBH": float(model["MBH"]),
                "ML": float(model["ML"]),
                "chi2": score,
                "chi2_losvd": losvd_score,
                "fit_statistic_value": score,
                "losvd_fit_statistic": losvd_fit_statistic,
                "losvd_conditioning": losvd_conditioning,
                "status": f"{status}_full",
                "julia_status_code": code,
                "run_id": run_id,
                "worker_id": worker_id,
            }

            if _suite_name(config) == "plunging_orbits":
                row["orbit_inner_rmin_scale"] = float(config["ORBIT_INNER_RMIN_SCALE"])

            # Preserve the remaining Julia diagnostics.
            #
            # Known outputs get descriptive names.
            # Anything added later by Julia is still retained.
            for result_index in range(2, len(batch_result)):
                if result_index < len(result_names):
                    name = result_names[result_index]
                else:
                    name = f"julia_result_{result_index}"

                row[name] = _scalar_at(
                    batch_result[result_index],
                    j,
                )

            if pm_metadata is not None:
                row.update(pm_metadata)
                if code == 0:
                    expected = row["chi2_joint"] if pm_mode == "joint" else losvd_score
                    if not np.isfinite(score) or not np.isclose(score, expected, rtol=1e-10, atol=1e-12):
                        raise RuntimeError(f"Inconsistent {pm_mode} score for model {row['model_id']}")
            if config.get("PROPER_MOTION_ENABLED") is False:
                row.update(dict.fromkeys(P.PM_RESULT_NAMES[:-1] + P.PM_REFIT_NAMES, np.nan))
            rows.append(row)

        _append_rows(output_path, rows)

        finished = len(completed_ids) + batch_start + len(batch_models)

        print(
            "[DETERMINISTIC BATCH COMPLETE]"
            f" models={first_model_id}-{last_model_id}"
            f" elapsed_s={batch_elapsed:.3f}"
            f" completed={finished}/{len(models)}",
            flush=True,
        )

    total_elapsed = time.perf_counter() - run_t0

    print(
        "[DETERMINISTIC COMPLETE]"
        f" models={len(models)}"
        f" elapsed_s={total_elapsed:.3f}"
        f" output={output_path}",
        flush=True,
    )

    return {
        "mode": "deterministic",
        "requested_models": len(models),
        "completed_models": len(models),
        "output_csv": output_path,
        "elapsed_s": total_elapsed,
    }
