"""Read-only Draco PM audit. Run from the OSPM root. No OSPM imports or data writes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path("Data/Galaxy_Profiles/Draco/proper_motion")
prep = root / "prepared"
meta = json.loads((prep / "Draco_Vitral_provenance.json").read_text())
assert (meta["ra0_deg"],meta["dec0_deg"],meta["distance_pc"]) == (260.0517,57.9153,76000.0)
raw = np.loadtxt(root / "Vitral2024/DRACO_STARS.dat")
assert raw.shape == (364,9) and np.isfinite(raw).all() and not np.any(raw == -9999)
ra,dec,u,eu,v,ev,mag1,mag2,ids = raw.T
assert np.array_equal(np.sort(ids),np.arange(1,365))
l,b,b0 = np.deg2rad(ra-260.0517),np.deg2rad(dec),np.deg2rad(57.9153)
D = 76000.
z = np.sin(b0)*np.sin(b)+np.cos(b0)*np.cos(b)*np.cos(l)
x = D*np.cos(b)*np.sin(l)/z
y = D*(np.cos(b0)*np.sin(b)-np.sin(b0)*np.cos(b)*np.cos(l))/z
R = np.hypot(x,y)
pa = np.rad2deg(np.arctan2(x,y))%360
# Local direction pointing away from the OSPM center in each star's tangent plane.
east = np.cos(b0)*np.sin(l)
north = np.sin(b)*np.cos(b0)*np.cos(l)-np.cos(b)*np.sin(b0)
s,c = east/np.hypot(east,north),north/np.hypot(east,north)
k = 4.74047*D/1000
vr,vt = k*(u*s+v*c),k*(u*c-v*s)
er,et = k*np.hypot(eu*s,ev*c),k*np.hypot(eu*c,ev*s)
cov = k*k*s*c*(eu**2-ev**2)
np.testing.assert_allclose(np.hypot(vr,vt),k*np.hypot(u,v),atol=1e-10)
order = np.sort(R)
gap = np.argmax(np.diff(order))
edges = np.geomspace(order[0],order[gap],5)
ap = np.where(R>order[gap],5,1+np.searchsorted(edges[1:-1],R,side="right"))
assert np.array_equal(np.bincount(ap)[1:],[49,75,101,105,34])
expected = dict(ra=ra,dec=dec,pmra=u,pmra_err=eu,pmdec=v,pmdec_err=ev,F606W=mag1,F814W=mag2,
    x_east_pc=x,y_north_pc=y,r_pc=R,sky_pa_deg=pa,v_east_kms=k*u,v_north_kms=k*v,
    v_east_err_kms=k*eu,v_north_err_kms=k*ev,v_pm_r_kms=vr,v_pm_t_kms=vt,
    v_pm_r_err_kms=er,v_pm_t_err_kms=et,v_pm_rt_cov_kms2=cov)
for suffix in ("","_binned"):
    path = prep / f"Draco_Vitral_PM_stars{suffix}.csv"
    df = pd.read_csv(path).set_index("catalog_id",verify_integrity=True)
    assert len(df)==364 and set(df.index)==set(ids), path
    df = df.loc[ids]
    if suffix:
        expected.update(field_id=np.where(ap==5,2,1),aperture_id=ap)
    failed = set()
    for name, values in expected.items():
        actual = df[name].to_numpy(float)
        bad = ~np.isclose(actual,values,rtol=0,atol=1e-8)
        if bad.any():
            failed.update(ids[bad].astype(int))
            print(name,"failed",bad.sum(),"max abs difference",np.max(abs(actual-values)),"first IDs",ids[bad][:10])
    print(path.name,364-len(failed),"of 364 matched")
    if failed:
        raise SystemExit("Mismatch. Review the reported columns before fitting.")
print("PASS: both files, all IDs, projected coordinates, velocities, errors, covariance and bin assignments")
