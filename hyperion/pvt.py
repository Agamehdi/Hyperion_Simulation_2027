"""
Black-oil PVT correlations (vectorised over pressure).

Units: pressure psia, temperature degF, API, gas specific gravity (air = 1),
Rs scf/stb, Bo rb/stb, Bg rb/scf, viscosity cp.

Oil   : Standing, Vasquez-Beggs, Glaso, Al-Marhoun, Petrosky-Farshad  (Pb, Rs, Bo)
        Beggs-Robinson / Glaso / Kartoatmodjo dead-oil viscosity, Beggs-Robinson live oil,
        Vasquez-Beggs undersaturated viscosity and compressibility.
Gas   : Sutton / Standing pseudo-criticals, Wichert-Aziz sour-gas correction,
        Z by Hall-Yarborough, Dranchuk-Abou-Kassem, Papay; Lee-Gonzalez-Eakin viscosity.
Water : McCain Bw and viscosity.
"""
from __future__ import annotations

import numpy as np

OIL_CORRS = ["Standing", "Vasquez-Beggs", "Glaso", "Al-Marhoun", "Petrosky-Farshad"]
DEAD_VISC = ["Beggs-Robinson", "Glaso", "Kartoatmodjo"]
Z_CORRS = ["Hall-Yarborough", "Dranchuk-Abou-Kassem", "Papay"]
PSEUDO = ["Sutton (natural gas)", "Standing (condensate)"]

FLUID_PRESETS = {
    "Black oil": dict(kind="oil", api=32.0, sg_gas=0.75, rsi=600.0, temp=200.0, note="Typical black oil: GOR 300-1000 scf/stb, Bo < 1.5."),
    "Heavy oil": dict(kind="oil", api=18.0, sg_gas=0.65, rsi=120.0, temp=140.0, note="Low API, little dissolved gas, viscous."),
    "Light oil": dict(kind="oil", api=40.0, sg_gas=0.80, rsi=1000.0, temp=220.0, note="High-API black oil close to volatile behaviour."),
    "Volatile oil": dict(kind="oil", api=45.0, sg_gas=0.85, rsi=1800.0, temp=240.0, note="GOR 1750-3200 scf/stb, Bo > 2: black-oil correlations are approximate."),
    "Dry gas": dict(kind="gas", api=50.0, sg_gas=0.62, rsi=0.0, temp=200.0, note="Mostly methane, no liquid drop-out."),
    "Wet gas": dict(kind="gas", api=55.0, sg_gas=0.72, rsi=0.0, temp=200.0, note="Liquids at the separator only."),
    "Gas condensate": dict(kind="gas", api=55.0, sg_gas=0.85, rsi=0.0, temp=230.0, note="Rich gas: Standing condensate pseudo-criticals recommended."),
}

PVT_DEFAULTS = {
    "pvt_fluid": "Black oil", "pvt_api": 32.0, "pvt_sg_gas": 0.75, "pvt_rsi": 600.0, "pvt_temp": 200.0,
    "pvt_salinity": 3.0, "pvt_co2": 0.0, "pvt_h2s": 0.0, "pvt_n2": 0.0,
    "pvt_oil_corr": "Standing", "pvt_dead_visc": "Beggs-Robinson", "pvt_z_corr": "Hall-Yarborough",
    "pvt_pseudo": "Sutton (natural gas)", "pvt_pmax": 6000.0, "pvt_cf": 4e-6, "pvt_cw": 3e-6,
}


def sg_oil(api):
    return 141.5 / (131.5 + api)


# ----------------------------------------------------------------------------- bubble point / Rs
def _vb_c(api):
    return (0.0362, 1.0937, 25.7240) if api <= 30 else (0.0178, 1.1870, 23.9310)


def bubble_point(corr, rs, api, sg_gas, temp):
    rs = max(float(rs), 1e-6)
    go = sg_oil(api)
    tr = temp + 460.0
    if corr == "Standing":
        a = 0.00091 * temp - 0.0125 * api
        return 18.2 * ((rs / sg_gas) ** 0.83 * 10 ** a - 1.4)
    if corr == "Vasquez-Beggs":
        c1, c2, c3 = _vb_c(api)
        return (rs / (c1 * sg_gas * np.exp(c3 * api / tr))) ** (1.0 / c2)
    if corr == "Glaso":
        x = (rs / sg_gas) ** 0.816 * temp ** 0.172 / api ** 0.989
        lx = np.log10(x)
        return 10 ** (1.7669 + 1.7447 * lx - 0.30218 * lx ** 2)
    if corr == "Al-Marhoun":
        return 5.38088e-3 * rs ** 0.715082 * sg_gas ** -1.87784 * go ** 3.1437 * tr ** 1.32657
    if corr == "Petrosky-Farshad":
        x = 4.561e-5 * temp ** 1.3911 - 7.916e-4 * api ** 1.5410
        return 112.727 * (rs ** 0.5774 / sg_gas ** 0.8439 * 10 ** x - 12.340)
    raise ValueError(corr)


def rs_sat(corr, p, api, sg_gas, temp):
    """Solution GOR of saturated oil at pressure p (p <= Pb)."""
    p = np.maximum(np.asarray(p, dtype=float), 14.7)
    go = sg_oil(api)
    tr = temp + 460.0
    if corr == "Standing":
        x = 0.0125 * api - 0.00091 * temp
        return sg_gas * ((p / 18.2 + 1.4) * 10 ** x) ** 1.2048
    if corr == "Vasquez-Beggs":
        c1, c2, c3 = _vb_c(api)
        return c1 * sg_gas * p ** c2 * np.exp(c3 * api / tr)
    if corr == "Glaso":
        inner = np.maximum(14.1811 - 3.3093 * np.log10(p), 0.0)
        pb_star = 10 ** (2.8869 - inner ** 0.5)
        return sg_gas * (api ** 0.989 / temp ** 0.172 * pb_star) ** 1.2255
    if corr == "Al-Marhoun":
        return (185.843208 * sg_gas ** 1.877840 * go ** -3.1437 * tr ** -1.32657 * p) ** 1.398441
    if corr == "Petrosky-Farshad":
        x = 4.561e-5 * temp ** 1.3911 - 7.916e-4 * api ** 1.5410
        return ((p / 112.727 + 12.340) * sg_gas ** 0.8439 * 10 ** (-x)) ** 1.73184
    raise ValueError(corr)


def bo_sat(corr, rs, api, sg_gas, temp):
    rs = np.maximum(np.asarray(rs, dtype=float), 0.0)
    go = sg_oil(api)
    if corr == "Standing":
        return 0.9759 + 0.00012 * (rs * (sg_gas / go) ** 0.5 + 1.25 * temp) ** 1.2
    if corr == "Vasquez-Beggs":
        c = (4.677e-4, 1.751e-5, -1.811e-8) if api <= 30 else (4.670e-4, 1.100e-5, 1.337e-9)
        return 1.0 + c[0] * rs + (temp - 60.0) * (api / sg_gas) * (c[1] + c[2] * rs)
    if corr == "Glaso":
        b = rs * (sg_gas / go) ** 0.526 + 0.968 * temp
        lb = np.log10(np.maximum(b, 1e-6))
        return 1.0 + 10 ** (-6.58511 + 2.91329 * lb - 0.27683 * lb ** 2)
    if corr == "Al-Marhoun":
        f = rs ** 0.74239 * sg_gas ** 0.323294 * go ** -1.20204
        return 0.497069 + 0.862963e-3 * (temp + 460.0) + 0.182594e-2 * f + 0.318099e-5 * f ** 2
    if corr == "Petrosky-Farshad":
        return 1.0113 + 7.2046e-5 * (rs ** 0.3738 * (sg_gas ** 0.2914 / go ** 0.6265) + 0.24626 * temp ** 0.5371) ** 3.0936
    raise ValueError(corr)


def oil_compressibility(p, rsb, api, sg_gas, temp):
    """Vasquez-Beggs undersaturated oil compressibility (1/psi)."""
    p = np.maximum(np.asarray(p, dtype=float), 14.7)
    return np.maximum((-1433.0 + 5.0 * rsb + 17.2 * temp - 1180.0 * sg_gas + 12.61 * api) / (1e5 * p), 1e-7)


# ----------------------------------------------------------------------------- oil viscosity
def dead_oil_visc(corr, api, temp):
    if corr == "Beggs-Robinson":
        x = temp ** -1.163 * np.exp(6.9824 - 0.04658 * api)
        return 10 ** x - 1.0
    if corr == "Glaso":
        return 3.141e10 * temp ** -3.444 * np.log10(api) ** (10.313 * np.log10(temp) - 36.447)
    if corr == "Kartoatmodjo":
        return 16.0e8 * temp ** -2.8177 * np.log10(api) ** (5.7526 * np.log10(temp) - 26.9718)
    raise ValueError(corr)


def live_oil_visc(mu_od, rs):
    a = 10.715 * (rs + 100.0) ** -0.515
    b = 5.44 * (rs + 150.0) ** -0.338
    return a * mu_od ** b


def undersat_visc(mu_ob, p, pb):
    p = np.asarray(p, dtype=float)
    m = 2.6 * p ** 1.187 * np.exp(-11.513 - 8.98e-5 * p)
    return mu_ob * (p / pb) ** m


# ----------------------------------------------------------------------------- gas
def pseudo_critical(sg_gas, method="Sutton (natural gas)", co2=0.0, h2s=0.0, n2=0.0):
    """Returns (Ppc psia, Tpc degR) with Wichert-Aziz correction for CO2/H2S (mole fractions)."""
    g = sg_gas
    if method.startswith("Standing"):
        ppc, tpc = 706.0 - 51.7 * g - 11.1 * g ** 2, 187.0 + 330.0 * g - 71.5 * g ** 2
    else:
        ppc, tpc = 756.8 - 131.07 * g - 3.6 * g ** 2, 169.2 + 349.5 * g - 74.0 * g ** 2
    # simple N2 mixing (Kay) on top of the HC estimate
    ppc = (1 - n2) * ppc + n2 * 493.0
    tpc = (1 - n2) * tpc + n2 * 227.0
    a, b = co2 + h2s, h2s
    if a > 0:
        eps = 120.0 * (a ** 0.9 - a ** 1.6) + 15.0 * (b ** 0.5 - b ** 4)
        tpc_c = tpc - eps
        ppc = ppc * tpc_c / (tpc + b * (1 - b) * eps)
        tpc = tpc_c
    return ppc, tpc


def z_papay(ppr, tpr):
    return 1.0 - 3.52 * ppr / 10 ** (0.9813 * tpr) + 0.274 * ppr ** 2 / 10 ** (0.8157 * tpr)


def z_hall_yarborough(ppr, tpr):
    ppr = np.asarray(ppr, dtype=float)
    t = 1.0 / tpr
    A = 0.06125 * t * np.exp(-1.2 * (1 - t) ** 2)
    B = t * (14.76 - 9.76 * t + 4.58 * t ** 2)
    Cc = t * (90.7 - 242.2 * t + 42.4 * t ** 2)
    D = 2.18 + 2.82 * t
    y = np.full_like(ppr, 0.001)
    for _ in range(60):
        f = -A * ppr + (y + y ** 2 + y ** 3 - y ** 4) / (1 - y) ** 3 - B * y ** 2 + Cc * y ** D
        df = (1 + 4 * y + 4 * y ** 2 - 4 * y ** 3 + y ** 4) / (1 - y) ** 4 - 2 * B * y + Cc * D * y ** (D - 1)
        y = np.clip(y - f / df, 1e-8, 0.95)
    return np.where(ppr > 0, A * ppr / y, 1.0)


_DAK = (0.3265, -1.0700, -0.5339, 0.01569, -0.05165, 0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210)


def z_dak(ppr, tpr):
    a = _DAK
    ppr = np.asarray(ppr, dtype=float)
    T = tpr
    c1 = a[0] + a[1] / T + a[2] / T ** 3 + a[3] / T ** 4 + a[4] / T ** 5
    c2 = a[5] + a[6] / T + a[7] / T ** 2
    c3 = a[8] * (a[6] / T + a[7] / T ** 2)

    def f(z):
        r = 0.27 * ppr / (z * T)
        return z - (1 + c1 * r + c2 * r ** 2 - c3 * r ** 5 + a[9] * (1 + a[10] * r ** 2) * r ** 2 / T ** 3 * np.exp(-a[10] * r ** 2))

    z = np.ones_like(ppr)
    for _ in range(60):
        h = 1e-6
        fz = f(z)
        d = (f(z + h) - fz) / h
        z = np.clip(z - fz / np.where(np.abs(d) > 1e-12, d, 1e-12), 0.2, 3.0)
    return z


def z_factor(method, p, temp, sg_gas, pseudo="Sutton (natural gas)", co2=0.0, h2s=0.0, n2=0.0):
    ppc, tpc = pseudo_critical(sg_gas, pseudo, co2, h2s, n2)
    ppr = np.asarray(p, dtype=float) / ppc
    tpr = (temp + 460.0) / tpc
    if method == "Papay":
        return np.clip(z_papay(ppr, tpr), 0.2, 3.0)
    if method == "Dranchuk-Abou-Kassem":
        return z_dak(ppr, tpr)
    return z_hall_yarborough(ppr, tpr)


def gas_fvf(z, p, temp):
    """Bg in rb/scf."""
    return 0.005035 * z * (temp + 460.0) / np.maximum(np.asarray(p, dtype=float), 14.7)


def gas_visc_lge(p, temp, z, sg_gas):
    tr = temp + 460.0
    ma = 28.97 * sg_gas
    rho = 1.4935e-3 * np.asarray(p, dtype=float) * ma / (z * tr)   # g/cc
    k = (9.4 + 0.02 * ma) * tr ** 1.5 / (209.0 + 19.0 * ma + tr)
    x = 3.5 + 986.0 / tr + 0.01 * ma
    y = 2.4 - 0.2 * x
    return 1e-4 * k * np.exp(x * rho ** y)


# ----------------------------------------------------------------------------- water
def water_fvf(p, temp):
    p = np.asarray(p, dtype=float)
    dvt = -1.0001e-2 + 1.33391e-4 * temp + 5.50654e-7 * temp ** 2
    dvp = -1.95301e-9 * p * temp - 1.72834e-13 * p ** 2 * temp - 3.58922e-7 * p - 2.25341e-10 * p ** 2
    return (1 + dvt) * (1 + dvp)


def water_visc(p, temp, salinity_wt):
    s = salinity_wt
    a = 109.574 - 8.40564 * s + 0.313314 * s ** 2 + 8.72213e-3 * s ** 3
    b = -1.12166 + 2.63951e-2 * s - 6.79461e-4 * s ** 2 - 5.47119e-5 * s ** 3 + 1.55586e-6 * s ** 4
    mu1 = a * temp ** b
    p = np.asarray(p, dtype=float)
    return mu1 * (0.9994 + 4.0295e-5 * p + 3.1062e-9 * p ** 2)


# ----------------------------------------------------------------------------- full table
def params_from_cfg(cfg):
    g = lambda k: cfg.get(k, PVT_DEFAULTS[k])
    return dict(api=float(g("pvt_api")), sg_gas=float(g("pvt_sg_gas")), rsi=float(g("pvt_rsi")), temp=float(g("pvt_temp")),
                salinity=float(g("pvt_salinity")), co2=float(g("pvt_co2")), h2s=float(g("pvt_h2s")), n2=float(g("pvt_n2")),
                oil_corr=g("pvt_oil_corr"), dead_visc=g("pvt_dead_visc"), z_corr=g("pvt_z_corr"), pseudo=g("pvt_pseudo"),
                pmax=float(g("pvt_pmax")), cf=float(g("pvt_cf")), cw=float(g("pvt_cw")))


def oil_table(p, api, sg_gas, rsi, temp, oil_corr="Standing", dead_visc="Beggs-Robinson", z_corr="Hall-Yarborough",
              pseudo="Sutton (natural gas)", salinity=3.0, co2=0.0, h2s=0.0, n2=0.0, **_):
    """All black-oil properties on the pressure grid p. Returns dict of arrays + 'pb'."""
    p = np.maximum(np.asarray(p, dtype=float), 14.7)
    pb = float(max(bubble_point(oil_corr, rsi, api, sg_gas, temp), 14.7)) if rsi > 0 else 14.7
    rs = np.where(p < pb, np.minimum(rs_sat(oil_corr, p, api, sg_gas, temp), rsi), rsi)
    bob = float(bo_sat(oil_corr, rsi, api, sg_gas, temp))
    bo = np.where(p < pb, bo_sat(oil_corr, rs, api, sg_gas, temp), 0.0)
    # undersaturated: integrated Vasquez-Beggs compressibility  Bo = Bob * (Pb/P)^A
    A = max((-1433.0 + 5.0 * rsi + 17.2 * temp - 1180.0 * sg_gas + 12.61 * api) * 1e-5, 1e-7)
    bo = np.where(p >= pb, bob * (pb / p) ** A, bo)
    co = np.where(p >= pb, oil_compressibility(p, rsi, api, sg_gas, temp), np.nan)
    mu_od = float(dead_oil_visc(dead_visc, api, temp))
    mu_ob = float(live_oil_visc(mu_od, rsi))
    muo = np.where(p < pb, live_oil_visc(mu_od, rs), undersat_visc(mu_ob, p, pb))
    z = z_factor(z_corr, p, temp, sg_gas, pseudo, co2, h2s, n2)
    bg = gas_fvf(z, p, temp)
    mug = gas_visc_lge(p, temp, z, sg_gas)
    go = sg_oil(api)
    rho_o = (62.4 * go + 0.0136 * rs * sg_gas) / bo
    bt = bo + np.maximum(rsi - rs, 0) * bg
    return {"p": p, "pb": pb, "rs": rs, "bo": bo, "bt": bt, "co": co, "muo": muo, "mu_od": mu_od, "z": z, "bg": bg,
            "bg_cf": bg * 5.615, "mug": mug, "rho_o": rho_o, "bw": water_fvf(p, temp), "muw": water_visc(p, temp, salinity)}


def gas_table(p, sg_gas, temp, z_corr="Hall-Yarborough", pseudo="Sutton (natural gas)", co2=0.0, h2s=0.0, n2=0.0,
              salinity=3.0, **_):
    p = np.maximum(np.asarray(p, dtype=float), 14.7)
    z = z_factor(z_corr, p, temp, sg_gas, pseudo, co2, h2s, n2)
    bg = gas_fvf(z, p, temp)
    tr = temp + 460.0
    ma = 28.97 * sg_gas
    rho_g = p * ma / (z * 10.732 * tr)
    cg = np.gradient(-np.log(bg), p) if len(p) > 2 else np.full_like(p, np.nan)
    return {"p": p, "z": z, "bg": bg, "bg_cf": bg * 5.615, "eg": 1.0 / (bg * 5.615), "mug": gas_visc_lge(p, temp, z, sg_gas),
            "rho_g": rho_g, "cg": cg, "p_z": p / z, "bw": water_fvf(p, temp), "muw": water_visc(p, temp, salinity)}


def grid(pmax, n=160):
    return np.linspace(14.7, max(float(pmax), 500.0), n)


def compare_oil(p, api, sg_gas, rsi, temp, **_):
    """Rs, Bo, Pb for every oil correlation (for overlay plots)."""
    out = {}
    for c in OIL_CORRS:
        try:
            tab = oil_table(p, api, sg_gas, rsi, temp, oil_corr=c)
            out[c] = {"rs": tab["rs"], "bo": tab["bo"], "pb": tab["pb"]}
        except (FloatingPointError, ValueError, OverflowError):
            continue
    return out


def compare_z(p, temp, sg_gas, pseudo="Sutton (natural gas)", co2=0.0, h2s=0.0, n2=0.0, **_):
    return {m: z_factor(m, p, temp, sg_gas, pseudo, co2, h2s, n2) for m in Z_CORRS}


def compare_dead_visc(api_grid, temp):
    return {c: dead_oil_visc(c, api_grid, temp) for c in DEAD_VISC}


class PVTLookup:
    """Fast interpolation of a PVT table built once for a run."""

    def __init__(self, cfg, pmax=None, n=220):
        self.prm = params_from_cfg(cfg)
        pm = max(self.prm["pmax"], float(pmax or 0) * 1.25, 1000.0)
        self.p = grid(pm, n)
        self.gas = cfg.get("field_type") == "Gas Field"
        if self.gas:
            self.tab = gas_table(self.p, **self.prm)
            self.pb = None
        else:
            self.tab = oil_table(self.p, **self.prm)
            self.pb = self.tab["pb"]

    def __call__(self, key, p):
        return np.interp(np.asarray(p, dtype=float), self.p, self.tab[key])
