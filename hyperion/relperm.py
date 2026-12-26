"""
Relative permeability: Corey and LET models, water-oil and gas-oil sets,
fractional flow and Buckley-Leverett / Welge analysis.
"""
from __future__ import annotations

import numpy as np

MODELS = ["Corey", "LET"]
WETTABILITY = {
    "Water-wet": dict(rp_swc=0.25, rp_sorw=0.25, rp_krw_max=0.30, rp_kro_max=0.90, rp_nw=3.0, rp_no=2.0),
    "Mixed-wet": dict(rp_swc=0.20, rp_sorw=0.20, rp_krw_max=0.50, rp_kro_max=0.85, rp_nw=2.5, rp_no=2.5),
    "Oil-wet": dict(rp_swc=0.12, rp_sorw=0.15, rp_krw_max=0.75, rp_kro_max=0.80, rp_nw=1.8, rp_no=3.5),
}
RP_DEFAULTS = {
    "rp_model": "Corey", "rp_wettability": "Water-wet",
    "rp_swc": 0.25, "rp_sorw": 0.25, "rp_krw_max": 0.30, "rp_kro_max": 0.90, "rp_nw": 3.0, "rp_no": 2.0,
    "rp_lw": 2.5, "rp_ew": 1.5, "rp_tw": 1.2, "rp_lo": 2.5, "rp_eo": 1.5, "rp_to": 1.2,
    "rp_sgc": 0.05, "rp_sorg": 0.15, "rp_krg_max": 0.70, "rp_ng": 2.0, "rp_nog": 2.5,
    "rp_vdp": 0.70,
    "rp_lg": 2.0, "rp_eg": 1.5, "rp_tg": 1.2, "rp_log": 2.5, "rp_eog": 1.5, "rp_tog": 1.2,
}


def _norm(s, lo, hi):
    return np.clip((np.asarray(s, dtype=float) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def _let(x, L, E, T):
    x = np.clip(x, 0.0, 1.0)
    num = x ** L
    den = num + E * (1.0 - x) ** T
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def params_from_cfg(cfg):
    return {k: cfg.get(k, v) for k, v in RP_DEFAULTS.items()}


def kr_water_oil(sw, p):
    """krw, krow as functions of Sw (two-phase water-oil)."""
    swn = _norm(sw, p["rp_swc"], 1.0 - p["rp_sorw"])
    if p["rp_model"] == "LET":
        krw = p["rp_krw_max"] * _let(swn, p["rp_lw"], p["rp_ew"], p["rp_tw"])
        kro = p["rp_kro_max"] * _let(1.0 - swn, p["rp_lo"], p["rp_eo"], p["rp_to"])
    else:
        krw = p["rp_krw_max"] * swn ** p["rp_nw"]
        kro = p["rp_kro_max"] * (1.0 - swn) ** p["rp_no"]
    return krw, kro


def kr_gas_oil(sg, p):
    """krg, krog as functions of Sg (gas-oil at connate water)."""
    swc, sorg, sgc = p["rp_swc"], p["rp_sorg"], p["rp_sgc"]
    sg = np.asarray(sg, dtype=float)
    sgn = _norm(sg, sgc, 1.0 - swc - sorg)
    son = _norm(1.0 - swc - sg, sorg, 1.0 - swc)   # normalised liquid (oil) saturation
    if p["rp_model"] == "LET":
        krg = p["rp_krg_max"] * _let(sgn, p["rp_lg"], p["rp_eg"], p["rp_tg"])
        kro = p["rp_kro_max"] * _let(son, p["rp_log"], p["rp_eog"], p["rp_tog"])
    else:
        krg = p["rp_krg_max"] * sgn ** p["rp_ng"]
        kro = p["rp_kro_max"] * son ** p["rp_nog"]
    return krg, kro


def frac_flow(sw, p, muo, muw):
    krw, kro = kr_water_oil(sw, p)
    lw, lo = krw / muw, kro / muo
    tot = lw + lo
    return np.where(tot > 0, lw / np.where(tot > 0, tot, 1.0), 0.0)


def buckley_leverett(p, muo, muw, n=600):
    """Welge analysis. Returns dict with Sw grid, fw, front saturation, breakthrough values and the
    post-breakthrough recovery table (E_D vs outlet fw, PVI)."""
    swc, sor = p["rp_swc"], p["rp_sorw"]
    sw = np.linspace(swc, 1.0 - sor, n)
    fw = frac_flow(sw, p, muo, muw)
    dfw = np.gradient(fw, sw)
    slope = np.where(sw > swc + 1e-6, fw / np.maximum(sw - swc, 1e-9), 0.0)
    k = int(np.argmax(slope))
    swf, fwf = float(sw[k]), float(fw[k])
    sw_bt = swc + (swf - swc) / max(fwf, 1e-9)
    ed_bt = (sw_bt - swc) / (1.0 - swc)
    pvi_bt = (sw_bt - swc)
    # after breakthrough: outlet saturation Sw2 >= Swf
    sw2 = sw[k:]
    fw2 = fw[k:]
    d2 = np.maximum(dfw[k:], 1e-9)
    sw_avg = np.minimum(sw2 + (1.0 - fw2) / d2, 1.0 - sor)
    ed = (sw_avg - swc) / (1.0 - swc)
    pvi = 1.0 / d2
    ed = np.maximum.accumulate(ed)
    m_end = (p["rp_krw_max"] / muw) / max(p["rp_kro_max"] / muo, 1e-9)
    return {"sw": sw, "fw": fw, "dfw": dfw, "swf": swf, "fwf": fwf, "sw_bt": sw_bt, "ed_bt": ed_bt, "pvi_bt": pvi_bt,
            "ed": ed, "fw_out": fw2, "pvi": pvi, "ed_max": (1.0 - sor - swc) / (1.0 - swc), "M": m_end}


def layer_perms(vdp, n=200):
    """Dykstra-Parsons layering: log-normal k with coefficient V_DP, equal thickness, mean k = 1."""
    if vdp <= 1e-3:
        return np.ones(1)
    sigma = -np.log(1.0 - min(vdp, 0.95))
    q = (np.arange(n) + 0.5) / n
    # inverse normal CDF via Winitzki's erfinv approximation (no scipy needed)
    z = np.sqrt(2.0) * _erfinv(2.0 * q - 1.0)
    k = np.exp(sigma * z)
    return k / k.mean()


def _erfinv(y):
    a = 0.147
    ln = np.log(1.0 - y ** 2)
    t = 2.0 / (np.pi * a) + ln / 2.0
    return np.sign(y) * np.sqrt(np.sqrt(t ** 2 - ln / a) - t)


def layered_wc_table(bl, swc, vdp=0.7, n_layers=200, q_max=20.0, nq=600):
    """Water cut vs displacement recovery for a layered (non-communicating) reservoir.
    Each layer gets throughput proportional to its permeability and follows the Buckley-Leverett/Welge solution."""
    k = layer_perms(vdp, n_layers)
    Q = np.concatenate([[0.0], np.geomspace(1e-3, q_max, nq)])
    # single-layer relations vs pore volumes injected
    pvi_bt = bl["pvi_bt"]
    pv_tab = np.concatenate([[pvi_bt], bl["pvi"]])
    ed_tab = np.concatenate([[bl["ed_bt"]], bl["ed"]])
    fw_tab = np.concatenate([[bl["fwf"]], bl["fw_out"]])
    order = np.argsort(pv_tab)
    pv_tab, ed_tab, fw_tab = pv_tab[order], np.maximum.accumulate(ed_tab[order]), fw_tab[order]
    qj = Q[:, None] * k[None, :]
    ed_j = np.where(qj < pvi_bt, qj / (1.0 - swc), np.interp(qj, pv_tab, ed_tab))
    fw_j = np.where(qj < pvi_bt, 0.0, np.interp(qj, pv_tab, fw_tab))
    ed_tot = np.maximum.accumulate(ed_j.mean(axis=1))
    wc = (fw_j * k[None, :]).sum(axis=1) / k.sum()
    return {"ed": ed_tot, "wc": np.maximum.accumulate(wc), "q": Q, "k": k}


def water_cut_layered(ed, table):
    return np.interp(np.asarray(ed, dtype=float), table["ed"], table["wc"])


def water_cut_from_recovery(ed, bl):
    """Outlet water cut for a displacement efficiency E_D (fraction of the initial oil in the swept volume)."""
    ed = np.asarray(ed, dtype=float)
    fw = np.interp(ed, bl["ed"], bl["fw_out"], left=0.0, right=float(bl["fw_out"][-1]))
    return np.where(ed < bl["ed_bt"], 0.0, fw)
