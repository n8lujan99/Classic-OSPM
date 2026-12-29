"""Build empirical PM targets with the existing OSPM intrinsic dispersion estimator."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .Build_karl_observables import _intrinsic_dispersion_mle
else:
    from Build_karl_observables import _intrinsic_dispersion_mle


def build_targets(stars: pd.DataFrame, apertures: pd.DataFrame) -> pd.DataFrame:
    geometry = ["aperture_id", "field_id", "R_inner_pc", "R_outer_pc", "R_mean_pc",
                "PA_min_deg", "PA_max_deg", "PA_mean_deg", "N_pm"]
    stellar = ["aperture_id", "field_id", "r_pc", "sky_pa_deg", "x_east_pc", "y_north_pc",
               "v_pm_r_kms", "v_pm_r_err_kms", "v_pm_t_kms", "v_pm_t_err_kms"]
    for frame, columns in [(stars, stellar), (apertures, geometry)]:
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing PM columns: {sorted(missing)}")
        if not np.isfinite(frame[columns].to_numpy(float)).all():
            raise ValueError("Nonfinite PM aperture geometry or measurements")
    if stars.empty or apertures.empty or apertures.aperture_id.duplicated().any():
        raise ValueError("Empty data or duplicate PM aperture IDs")
    if set(stars.aperture_id) != set(apertures.aperture_id):
        raise ValueError("PM star and aperture IDs disagree")
    if (stars[["v_pm_r_err_kms", "v_pm_t_err_kms"]] <= 0).any().any():
        raise ValueError("PM velocity errors must be positive")
    if not np.allclose(stars.r_pc, np.hypot(stars.x_east_pc, stars.y_north_pc), rtol=1e-9, atol=1e-8):
        raise ValueError("PM radii disagree with projected positions")
    pa = np.degrees(np.arctan2(stars.x_east_pc, stars.y_north_pc)) % 360
    if not np.allclose((pa - stars.sky_pa_deg + 180) % 360 - 180, 0, atol=1e-7):
        raise ValueError("PM position angles disagree with projected positions")

    rows = []
    eps = 1e-8  # Allow rounded CSV endpoints in the membership audit only.
    for _, aperture in apertures.sort_values("aperture_id").iterrows():
        aid = int(aperture.aperture_id)
        group = stars.loc[stars.aperture_id == aid]
        if not (aid == aperture.aperture_id and int(aperture.field_id) == aperture.field_id
                and len(group) == aperture.N_pm and len(group) >= 2
                and (group.field_id == aperture.field_id).all()):
            raise ValueError(f"Inconsistent PM membership in aperture {aid}")
        rlo, rhi = aperture.R_inner_pc, aperture.R_outer_pc
        alo, ahi = aperture.PA_min_deg, aperture.PA_max_deg
        if not (0 <= rlo < rhi and rlo <= aperture.R_mean_pc <= rhi
                and 0 <= alo < ahi < 360 and ahi-alo < 180
                and alo <= aperture.PA_mean_deg <= ahi):
            raise ValueError(f"Invalid/nonlocal PM sector {aid}")
        if not ((group.r_pc >= rlo-eps) & (group.r_pc <= rhi+eps)
                & (group.sky_pa_deg >= alo-eps) & (group.sky_pa_deg <= ahi+eps)).all():
            raise ValueError(f"Stars outside their assigned PM sector {aid}")
        row = aperture.to_dict()
        row.update(aperture_id=aid, field_id=int(aperture.field_id), N_pm=len(group))
        for c in ("r", "t"):
            mu, sigma, lo, hi = _intrinsic_dispersion_mle(
                group[f"v_pm_{c}_kms"].to_numpy(float),
                group[f"v_pm_{c}_err_kms"].to_numpy(float)
            )
            row.update({
                f"mean_pm_{c}_kms": mu,
                f"sigma_pm_{c}_kms": sigma,
                f"sigma_pm_{c}_lo_kms": lo,
                f"sigma_pm_{c}_hi_kms": hi,
                f"sigma_pm_{c}_err_kms": 0.5 * (hi-lo),
            })
        rows.append(row)

    targets = pd.DataFrame(rows)
    if targets.N_pm.sum() != len(stars):
        raise ValueError("PM member counts do not close")
    for i, a in targets.iterrows():
        for _, b in targets.iloc[i+1:].iterrows():
            if (max(a.R_inner_pc, b.R_inner_pc) < min(a.R_outer_pc, b.R_outer_pc)
                    and max(a.PA_min_deg, b.PA_min_deg) < min(a.PA_max_deg, b.PA_max_deg)):
                raise ValueError("Overlapping PM sectors")
    return targets


def _path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Expected a nonempty PM path")
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    return p.resolve()


def _project_catalog(path, cfg):
    """Vitral relative HST motions. pmra is the local eastward component."""
    raw = np.loadtxt(path, comments="#", ndmin=2)
    if raw.shape[1] != 9 or len(raw) < 2:
        raise ValueError("Expected nine columns in the relative HST catalog")
    ra, dec, u, eu, v, ev, mag1, mag2, ids = raw.T
    required = raw[:, [0, 1, 2, 3, 4, 5, 8]]
    if not np.isfinite(required).all() or (required == -9999).any():
        raise ValueError("Missing astrometry, motion, error or catalog ID")
    if (eu <= 0).any() or (ev <= 0).any() or (ids != np.floor(ids)).any() or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid PM errors or duplicate/noninteger catalog IDs")
    a0, d0, distance = (float(cfg[k]) for k in ("RA0_DEG", "DEC0_DEG", "DISTANCE_PC"))
    if not (0 <= a0 < 360 and -90 < d0 < 90 and np.isfinite(distance) and distance > 0):
        raise ValueError("Invalid galaxy coordinates or distance")
    if ((ra < 0) | (ra >= 360) | (np.abs(dec) >= 90)).any():
        raise ValueError("Invalid sky coordinates")
    da, b, b0 = np.deg2rad(ra - a0), np.deg2rad(dec), np.deg2rad(d0)
    z = np.sin(b0)*np.sin(b) + np.cos(b0)*np.cos(b)*np.cos(da)
    if (z <= 0).any():
        raise ValueError("Star outside the tangent projection hemisphere")
    x = distance*np.cos(b)*np.sin(da)/z
    y = distance*(np.cos(b0)*np.sin(b) - np.sin(b0)*np.cos(b)*np.cos(da))/z
    # At the star, the outward velocity direction differs from the PA at the center.
    east = np.cos(b0)*np.sin(da)
    north = np.sin(b)*np.cos(b0)*np.cos(da) - np.cos(b)*np.sin(b0)
    norm = np.hypot(east, north)
    if (norm <= np.finfo(float).eps).any():
        raise ValueError("PM radial direction undefined at the center")
    s, c = east/norm, north/norm
    k = 4.74047*distance/1000.0
    return pd.DataFrame(dict(
        ra=ra, dec=dec, pmra=u, pmra_err=eu, pmdec=v, pmdec_err=ev,
        F606W=mag1, F814W=mag2, catalog_id=ids.astype(np.int64),
        x_east_pc=x, y_north_pc=y, r_pc=np.hypot(x,y),
        sky_pa_deg=np.degrees(np.arctan2(x,y)) % 360.0,
        v_east_kms=k*u, v_north_kms=k*v, v_east_err_kms=k*eu, v_north_err_kms=k*ev,
        v_pm_r_kms=k*(s*u+c*v), v_pm_t_kms=k*(c*u-s*v),
        v_pm_r_err_kms=k*np.hypot(s*eu,c*ev), v_pm_t_err_kms=k*np.hypot(c*eu,s*ev),
        v_pm_rt_cov_kms2=k*k*s*c*(eu**2-ev**2), source="Vitral2024_HSTPROMO"))


def _assign_sectors(stars, counts):
    """Use the largest radial gaps between fields, geometric bins within each field."""
    if not isinstance(counts, (list, tuple)) or not counts or any(type(n) is not int or n < 1 for n in counts):
        raise ValueError("bins_per_field must contain positive integers")
    if 2*sum(counts) > len(stars):
        raise ValueError("Insufficient stars for configured sectors")
    radii = stars.r_pc.to_numpy()
    order = np.argsort(radii, kind="stable")
    gaps = np.diff(radii[order])
    cuts = np.sort(np.argsort(-gaps, kind="stable")[:len(counts)-1]+1)
    if len(cuts) and (gaps[cuts-1] <= 0).any():
        raise ValueError("No distinct radial field gap")
    fields = np.zeros(len(stars), dtype=int)
    memberships = np.zeros_like(fields)
    rows = []
    for field, (idx, nbins) in enumerate(zip(np.split(order, cuts), counts), 1):
        edges = np.geomspace(radii[idx[0]], radii[idx[-1]], nbins+1)
        local = np.searchsorted(edges[1:-1], radii[idx], side="right")
        for j in range(nbins):
            members = idx[local == j]
            if len(members) < 2:
                raise ValueError(f"Field {field}, sector {j+1} has fewer than two stars")
            g = stars.iloc[members]
            aid = len(rows)+1
            fields[members], memberships[members] = field, aid
            rows.append(dict(aperture_id=aid, field_id=field, R_inner_pc=edges[j],
                R_outer_pc=edges[j+1], R_mean_pc=g.r_pc.mean(), PA_min_deg=g.sky_pa_deg.min(),
                PA_max_deg=g.sky_pa_deg.max(), PA_mean_deg=g.sky_pa_deg.mean(),
                x_mean_pc=g.x_east_pc.mean(), y_mean_pc=g.y_north_pc.mean(), N_pm=len(g)))
    return stars.assign(field_id=fields, aperture_id=memberships), pd.DataFrame(rows)


def _compare(path, frame, key):
    saved = pd.read_csv(path).set_index(key)
    new = frame.set_index(key)
    if not saved.index.is_unique or set(saved.index) != set(new.index):
        raise ValueError(f"{path}: missing, extra or duplicate {key}")
    saved = saved.loc[new.index]
    for col in new.columns:
        if col not in saved:
            raise ValueError(f"{path}: missing {col}")
        if col == "source":
            same = saved[col].eq(new[col]).to_numpy()
        else:
            tol = 1e-5 if col.startswith(("sigma_pm_", "mean_pm_")) else 1e-8
            same = np.isclose(saved[col].to_numpy(float), new[col].to_numpy(float), rtol=0, atol=tol)
        if not same.all():
            raise ValueError(f"{path}: mismatch in {col} at {key} {new.index[~same][:5].tolist()}")
    print(f"[PM CHECK] {len(new)} rows match {path}")


def prepare_pm(config, *, check=True):
    """Validate in memory by default. Existing products are never overwritten."""
    mode = str(config.get("PROPER_MOTION_MODE", "off")).strip().lower()
    if mode == "off":
        return None
    if mode not in ("diagnostic", "joint"):
        raise ValueError("Invalid PROPER_MOTION_MODE")
    if str(config.get("PROPER_MOTION_TARGET_MODE", "aperture_dispersion")).strip().lower() != "aperture_dispersion":
        raise ValueError("Expected aperture_dispersion targets")
    opts = config["DATA_PREP"]["proper_motion"]
    if opts.get("format") != "vitral_hst_relative":
        raise ValueError("Expected vitral_hst_relative catalog format")
    source = _path(opts["input_dat"])
    stars = _project_catalog(source, config)
    stars, apertures = _assign_sectors(stars, opts["bins_per_field"])
    expected = opts.get("expected_counts")
    if expected is not None and list(expected) != apertures.N_pm.tolist():
        raise ValueError(f"Unexpected PM membership counts: {apertures.N_pm.tolist()}")
    targets = build_targets(stars, apertures)
    for c in ("r", "t"):
        sigma = targets[f"sigma_pm_{c}_kms"].to_numpy()
        err = targets[f"sigma_pm_{c}_err_kms"].to_numpy()
        if not (np.isfinite(sigma).all() and (sigma >= 0).all() and np.isfinite(err).all() and (err > 0).all()):
            raise ValueError("Invalid PM dispersion or uncertainty")
    products = [(_path(config["PROPER_MOTION_STARS_CSV"]), stars, "catalog_id"),
                (_path(config["PROPER_MOTION_APERTURES_CSV"]), apertures, "aperture_id"),
                (_path(config["PROPER_MOTION_TARGETS_CSV"]), targets, "aperture_id")]
    if len({source, *(path for path, _, _ in products)}) != 4:
        raise ValueError("PM input and output paths must be distinct")
    missing = []
    for path, table, key in products:
        if path.exists():
            _compare(path, table, key)
        else:
            missing.append((path, table))
    if not check:
        created = []
        try:
            for path, table in missing:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8", newline="") as handle:
                    created.append(path)
                    table.to_csv(handle, index=False)
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    for path, _ in missing:
        print("[PM CHECK] missing, would create" if check else "[PM PREP] created", path)
    print(targets[["aperture_id", "field_id", "N_pm", "R_mean_pc", "sigma_pm_r_kms", "sigma_pm_t_kms"]].to_string(index=False))
    return stars, apertures, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stars", type=Path)
    parser.add_argument("--apertures", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--galaxy", help="Load the selected galaxy data-prep configuration")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="Read-only comparison with existing PM products")
    action.add_argument("--write", action="store_true", help="Create missing PM products only")
    args = parser.parse_args()
    if args.galaxy:
        if any((args.stars, args.apertures, args.out)):
            parser.error("Choose galaxy config or the explicit three-file audit")
        if __package__:
            from .Data_prep_wrapper import config_path, load_config
        else:
            from Data_prep_wrapper import config_path, load_config
        cfg = load_config(config_path(args.galaxy))
        if prepare_pm(cfg, check=not args.write) is None:
            print("[PM PREP] disabled by PROPER_MOTION_MODE")
        return
    # Preserve the explicitly requested, standalone prepared-table audit.
    if not all((args.stars, args.apertures, args.out)) or args.check or args.write:
        parser.error("Use --galaxy, or supply --stars, --apertures and --out")
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    targets = build_targets(pd.read_csv(args.stars), pd.read_csv(args.apertures))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        targets.to_csv(f, index=False)
    print("[PM TARGETS] empirical radial/PA sectors; marginal intrinsic dispersion MLE")
    print("[PM TARGETS] Interval errors symmetrized; no PM cross-covariance fit")
    print(targets[["aperture_id", "field_id", "N_pm", "R_mean_pc",
                   "sigma_pm_r_kms", "sigma_pm_r_err_kms",
                   "sigma_pm_t_kms", "sigma_pm_t_err_kms"]].to_string(index=False))
    print(f"[PM TARGETS] stars={targets.N_pm.sum()} output={args.out}")


if __name__ == "__main__":
    main()
