"""Build Carina LOS and light products from the validated Muñoz inputs."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true", help="Rebuild existing derived files")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    root = folder.parents[2]
    scripts = root / "OSPM" / "Data_Prep"
    os.environ["OSPM_GALAXY"] = "Carina"
    sys.path.insert(0, str(root))
    from OSPM.load_config import load_config
    cfg = load_config()
    prep = cfg["DATA_PREP"]
    sm = cfg["STELLAR_MODEL"]
    inputs = [Path(p).resolve() for p in (cfg["DATA_CSV"], cfg["SURFACE_BRIGHTNESS_CSV"], prep["abel_csv"])]
    outputs = [Path(p).resolve() for p in (cfg["KINEMATIC_BINS_CSV"], sm["tracer_grid_csv"], sm["grid_csv"], cfg["KARL_OBSERVABLES_CSV"])]
    require(all(p.parent == folder for p in inputs + outputs) and len(set(inputs + outputs)) == 7, "Unexpected paths. Check Carina config.")
    if any(p.exists() for p in outputs) and not args.replace:
        raise SystemExit("Derived files already exist. Use --replace to rebuild them.")
    stars, sb, abel = [pd.read_csv(p) for p in inputs]
    nu = abel.loc[abel.row_type == "resolved_abel"]
    require(len(stars) == 816 and not stars.duplicated(["ra", "dec"]).any(), "Check star sample")
    require(np.isfinite(stars[["ra", "dec", "r_pc", "vlos", "vlos_err"]]).all().all() and (stars.vlos_err > 0).all(), "Invalid star data")
    require(len(sb) == 14 and np.isclose(sb.light_frac.sum(), 1), "Check SB normalization")
    require(len(nu) == 256 and np.all(np.diff(nu.r_pc) > 0) and (nu.nu_pc3 > 0).all() and np.all(np.diff(nu.nu_pc3) <= 0), "Check resolved Abel density")
    require(np.isclose(nu.r_pc.max(), prep["abel_outer_transition_end_pc"]), "Abel endpoint mismatch")
    b = prep["losvd_bins"]
    edges = np.r_[0., np.geomspace(b["first_outer_pc"], b["last_outer_pc"], b["n_bins"])]
    counts = np.histogram(stars.r_pc, edges)[0]
    require(counts.sum() == len(stars) and counts.min() > 0 and edges[-1] <= min(sb.R_outer_pc.max(), nu.r_pc.max()), "Check radial coverage")
    vel = np.asarray(cfg["VELOCITY_EDGES"]) / 1000.
    require((stars.vlos - cfg["V_SYS_KMS"]).between(vel[0], vel[-1], inclusive="left").all(), "Velocity outside grid")
    bins, tracer, force, obs = outputs
    pd.DataFrame(dict(bin_id=np.arange(len(counts)), R_inner_pc=edges[:-1], R_outer_pc=edges[1:], R_mid_pc=(edges[:-1]+edges[1:])/2, N_vlos=counts)).to_csv(bins, index=False)
    mapping = scripts / "Observable_mapping.py"
    common = ["--surface-brightness", inputs[1], "--density-profile", inputs[2], "--q-axis-ratio", str(sm["q_axis_ratio"]), "--ltot", str(sm["Ltot"]), "--n-theta", "64"]
    subprocess.run([sys.executable, mapping, "build-axisymmetric-light-grid", *common, "--out", tracer], cwd=root, check=True)
    subprocess.run([sys.executable, mapping, "build-stellar-force-grid", *common, "--central-shells", "32", "--out", force], cwd=root, check=True)
    subprocess.run([sys.executable, scripts / "Build_karl_observables.py", "--config", folder / "Carina_OSPM_Config.py"], cwd=root, check=True)
    data = pd.read_csv(obs, low_memory=False)
    ap = data.loc[data.row_type == "aperture"]
    los = data.loc[data.row_type == "losvd_bin"]
    np.testing.assert_array_equal(ap.star_count, counts)
    np.testing.assert_allclose(los.velocity_low_kms, np.tile(vel[:-1], len(counts)), atol=1e-7)
    np.testing.assert_allclose(los.velocity_high_kms, np.tile(vel[1:], len(counts)), atol=1e-7)
    Path(cfg["CSV_PATH"]).parent.mkdir(parents=True, exist_ok=True)
    print(f"PASS: {counts.sum()} stars, counts {counts.tolist()}, {len(los)} LOSVD cells")


if __name__ == "__main__":
    main()
