"""
Material balance: Havlena-Odeh diagnostics (oil), p/Z (gas), drive indices and a
vectorised forward (Tarner-type) pressure / GOR prediction used by the PVT coupling.

Volumes: Np, Wp, Wi in MMstb; Gp, Gi in MMscf internally (Bscf in the UI); F in MMrb.
"""
from __future__ import annotations

import numpy as np

from . import relperm as R


def oil_terms(p, pi, lk, m=0.0, swc=0.2, cf=4e-6, cw=3e-6):
    """Expansion terms per unit STOIIP (rb/stb) at pressure p."""
    boi, rsi, bgi = lk("bo", pi), lk("rs", pi), lk("bg", pi)
    bo, rs, bg = lk("bo", p), lk("rs", p), lk("bg", p)
    eo = (bo - boi) + (rsi - rs) * bg
    eg = boi * (bg / bgi - 1.0)
    efw = boi * (cw * swc + cf) / (1.0 - swc) * (pi - p)
    return eo, eg, efw, (bo, rs, bg, boi, rsi, bgi)


def underground_withdrawal(np_, gp, wp, wi, gi, bo, rs, bg, bw):
    """F = Np(Bo + (Rp - Rs)Bg) + Wp Bw - Wi Bw - Gi Bg  (MMrb). Gp, Gi in MMscf."""
    return np_ * bo + np.maximum(gp - np_ * rs, 0.0) * bg + wp * bw - wi * bw - gi * bg


def _col(df, name, like):
    return df[name].to_numpy(float) if name in df.columns else np.zeros_like(like)


def havlena_odeh(df, lk, pi, m=0.0, swc=0.2, cf=4e-6, cw=3e-6, n_known=None):
    """df columns: Pressure, Np, Gp (Bscf), Wp, Wi, Gi (Bscf). Returns dict with F, Et, N fit and drive indices."""
    p = df["Pressure"].to_numpy(float)
    np_ = df["Np"].to_numpy(float)
    gp = _col(df, "Gp", p) * 1000.0
    wp = _col(df, "Wp", p)
    wi = _col(df, "Wi", p)
    gi = _col(df, "Gi", p) * 1000.0
    eo, eg, efw, (bo, rs, bg, boi, rsi, bgi) = oil_terms(p, pi, lk, m, swc, cf, cw)
    bw = lk("bw", p)
    F = underground_withdrawal(np_, gp, wp, wi, gi, bo, rs, bg, bw)
    Et = eo + m * eg + efw
    msk = Et > 1e-9
    n_fit = float(np.sum(F[msk] * Et[msk]) / np.sum(Et[msk] ** 2)) if msk.sum() >= 2 else np.nan
    n_use = float(n_known) if n_known else n_fit
    with np.errstate(divide="ignore", invalid="ignore"):
        campbell = np.where(msk, F / Et, np.nan)
        prod_void = np_ * bo + np.maximum(gp - np_ * rs, 0.0) * bg
        we = F - n_use * Et                           # residual = water influx needed to close MB
        den = np.where(prod_void > 0, prod_void, np.nan)
        di = {"Depletion (oil + gas expansion)": n_use * eo / den, "Gas cap": n_use * m * eg / den,
              "Rock & water compressibility": n_use * efw / den,
              "Water influx (net)": (we - wp * bw) / den,
              "Injection": (wi * bw + gi * bg) / den}
    # normalise so the indices sum to 1 (residual mismatch shown separately)
    di = {k: np.clip(np.nan_to_num(v), 0.0, None) for k, v in di.items()}
    tot = sum(di.values())
    di_n = {k: np.where(tot > 0, v / np.where(tot > 0, tot, 1), 0) for k, v in di.items()}
    r2 = np.nan
    if msk.sum() >= 3:
        pred = n_fit * Et[msk]
        ss_res = np.sum((F[msk] - pred) ** 2)
        ss_tot = np.sum((F[msk] - F[msk].mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {"F": F, "Et": Et, "Eo": eo, "Eg": eg, "Efw": efw, "N_fit": n_fit, "N_used": n_use, "r2": r2,
            "campbell": campbell, "we": we, "drive": di_n, "np": np_, "p": p, "bo": bo, "rs": rs, "bg": bg}


def gas_pz(df, lk, pi):
    """p/Z straight line. df columns: Pressure, Gp (Bscf). Returns G (Bscf) and the fit."""
    p = df["Pressure"].to_numpy(float)
    gp = df["Gp"].to_numpy(float)
    pz = p / lk("z", p)
    pzi = pi / float(lk("z", pi))
    x = np.concatenate([[0.0], gp])
    y = np.concatenate([[pzi], pz])
    b, a = np.polyfit(x, y, 1)
    G = -a / b if b < 0 else np.nan
    bg, bgi = lk("bg", p), float(lk("bg", pi))
    F = gp * 1000.0 * bg
    Eg = bg - bgi
    with np.errstate(divide="ignore", invalid="ignore"):
        g_ho = float(np.sum(F * Eg) / np.sum(Eg ** 2)) / 1000.0 if np.sum(Eg ** 2) > 0 else np.nan
    return {"pz": pz, "pzi": pzi, "gp": gp, "slope": b, "intercept": a, "G": G, "G_havlena": g_ho, "F": F, "Eg": Eg}


def forward_oil(N, Np, Wp, Wi, Gi, pi, lk, rp, aq=0.0, m=0.0, swc=None, cf=4e-6, cw=3e-6, iters=36):
    """Vectorised forward material balance over scenarios.

    N (S,) MMSTB; Np/Wp/Wi (S,T) cumulative MMstb; Gi (S,T) cumulative MMscf; pi (S,); aq (S,) fraction of
    oil voidage replaced by the aquifer. Returns pressure, producing GOR (scf/stb), cumulative gas (MMscf), Sg.
    """
    S, T = Np.shape
    swc = rp["rp_swc"] if swc is None else swc
    N = np.maximum(np.asarray(N, float), 1e-9)
    pi = np.asarray(pi, float)
    aq = np.broadcast_to(np.asarray(aq, float), (S,))
    boi, rsi, bgi = lk("bo", pi), lk("rs", pi), lk("bg", pi)
    pb = lk.pb or 14.7
    P = np.zeros((S, T))
    GOR = np.zeros((S, T))
    GP = np.zeros((S, T))
    SG = np.zeros((S, T))
    gp_prev = np.zeros(S)
    np_prev = np.zeros(S)
    r_prev = rsi.copy()
    p_lo_all, p_hi_all = np.full(S, 14.7), 1.2 * pi
    for i in range(T):
        npi, wpi, wii, gii = Np[:, i], Wp[:, i], Wi[:, i], Gi[:, i]
        gp = gp_prev + r_prev * np.maximum(npi - np_prev, 0.0)
        we = aq * npi * boi
        lo, hi = p_lo_all.copy(), p_hi_all.copy()
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            bo, rs, bg, bw = lk("bo", mid), lk("rs", mid), lk("bg", mid), lk("bw", mid)
            F = npi * bo + np.maximum(gp - npi * rs, 0.0) * bg + wpi * bw - wii * bw - gii * bg
            eo = (bo - boi) + (rsi - rs) * bg
            eg = boi * (bg / bgi - 1.0)
            efw = boi * (cw * swc + cf) / (1.0 - swc) * (pi - mid)
            g = F - N * (eo + m * eg + efw) - we
            pos = g > 0          # too much withdrawal for this expansion -> pressure is lower
            hi = np.where(pos, mid, hi)
            lo = np.where(pos, lo, mid)
        p = 0.5 * (lo + hi)
        bo, rs, bg = lk("bo", p), lk("rs", p), lk("bg", p)
        so = (1.0 - swc) * np.clip(1.0 - npi / N, 0.0, 1.0) * bo / boi
        sg = np.where(p < pb, np.clip(1.0 - swc - so, 0.0, 1.0 - swc), 0.0)
        krg, kro = R.kr_gas_oil(sg, rp)
        muo, mug = lk("muo", p), lk("mug", p)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = rs + krg / np.maximum(kro, 1e-4) * (muo * bo) / np.maximum(mug * bg, 1e-12)
        r = np.where(p < pb, np.clip(r, rs, 6e4), rsi)
        P[:, i], GOR[:, i], GP[:, i], SG[:, i] = p, r, gp, sg
        gp_prev, np_prev, r_prev = gp, npi, r
    return {"pressure": P, "gor": GOR, "gp": GP, "sg": SG}


def forward_gas(G_bcf, Gp_bcf, pi, lk, aq=0.0):
    """p/Z depletion (optionally with a constant fraction of voidage replaced by an aquifer)."""
    pzi = pi / lk("z", pi)
    frac = np.clip(Gp_bcf / np.maximum(G_bcf, 1e-9)[:, None] * (1.0 - np.asarray(aq, float).reshape(-1, 1)), 0.0, 0.999)
    pz = pzi[:, None] * (1.0 - frac)
    pz_tab = lk.p / lk.tab["z"]
    order = np.argsort(pz_tab)
    return np.interp(pz, pz_tab[order], lk.p[order])
