"""
Hyperion simulation engine (v5).

Pure numpy - no Streamlit. Physics and logic are ported 1:1 from Hyperion v4:
Arps decline Monte Carlo, slot management (Option A / B), facility limits,
recoverable-volume cap, economic limit, uptime, legacy WI/GI uplift,
pattern-based waterflood (sweep, breakthrough, VRR), economics, tornado proxy.
"""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta

import numpy as np

from . import mbal as MB
from . import pvt as PV
from . import relperm as RP

FIELD_TYPES = ["Oil Field", "Gas Field", "Oil Field with WI", "Oil Field with WI & GI"]
LEVELS = ["Well level", "Reservoir level"]


def is_reservoir_level(cfg):
    return str(cfg.get("forecast_level", "Well level")).startswith("Reservoir")


RES_COLS = ["name", "active", "inplace_min", "inplace_max", "plateau_min", "plateau_max", "rf_min", "rf_max",
            "ramp", "plfrac", "b", "start"]


def selected_reservoirs(cfg):
    """Rows of the multi-reservoir table that this run uses ([] = single-reservoir inputs)."""
    if not cfg.get("res_multi"):
        return []
    rows = [dict(r) for r in (cfg.get("res_table") or []) if r.get("active") and str(r.get("name", "")).strip()]
    run = str(cfg.get("res_run", "All active together"))
    if run.startswith("Only "):
        rows = [r for r in rows if str(r["name"]) == run[5:]]
    out = []
    for r in rows:
        try:
            out.append({k: (str(r[k]) if k == "name" else bool(r[k]) if k == "active" else float(r[k])) for k in RES_COLS})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def is_coupled(cfg):
    return bool(cfg.get("couple_pvt", False))


# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------
DIST_OPTIONS = ["Uniform", "Triangular", "Triangular (low mode)", "Triangular (high mode)", "Normal", "Lognormal",
                "PERT", "PERT (low mode)", "PERT (high mode)", "Log-uniform", "Beta (2,2)", "Discrete L/M/H (25/50/25)",
                "Fixed (mid value)"]
DIST_HELP = {
    "Uniform": "Every value between min and max equally likely.",
    "Triangular": "Mode in the middle of the range.",
    "Triangular (low mode)": "Most likely value at 25 % of the range – skewed to the low side.",
    "Triangular (high mode)": "Most likely value at 75 % of the range – skewed to the high side.",
    "Normal": "Mean at mid-range, σ = range / 6, truncated at min / max.",
    "Lognormal": "Min / max are the 1st / 99th percentiles (right-skewed), truncated. Needs min > 0.",
    "PERT": "Smooth Beta-PERT, mode at mid-range – less weight in the tails than triangular.",
    "PERT (low mode)": "Beta-PERT with mode at 25 % of the range.",
    "PERT (high mode)": "Beta-PERT with mode at 75 % of the range.",
    "Log-uniform": "Uniform in log space – for ranges spanning orders of magnitude. Needs min > 0.",
    "Beta (2,2)": "Symmetric bell on [min, max] with no tails outside.",
    "Discrete L/M/H (25/50/25)": "Only three values: min, mid, max with 25 / 50 / 25 % probability.",
    "Fixed (mid value)": "No uncertainty: always the mid-point.",
}


def _pert(low, mode, high, size):
    a = 1.0 + 4.0 * (mode - low) / (high - low)
    b = 1.0 + 4.0 * (high - mode) / (high - low)
    return low + np.random.beta(a, b, size=size) * (high - low)


def sample_range(rng, dist="Uniform", size=None):
    """Sample in [low, high] with the chosen distribution (see DIST_OPTIONS)."""
    low, high = float(rng[0]), float(rng[1])
    if high < low:
        low, high = high, low
    mid = (low + high) / 2.0
    if high == low or dist == "Fixed (mid value)":
        return np.full(size, mid) if size else mid
    span = high - low
    if dist == "Triangular":
        return np.random.triangular(low, mid, high, size=size)
    if dist == "Triangular (low mode)":
        return np.random.triangular(low, low + 0.25 * span, high, size=size)
    if dist == "Triangular (high mode)":
        return np.random.triangular(low, low + 0.75 * span, high, size=size)
    if dist == "Normal":
        return np.clip(np.random.normal(mid, max(span / 6.0, 1e-9), size=size), low, high)
    if dist == "Lognormal" and low > 0:
        mu = 0.5 * (np.log(low) + np.log(high))
        sg = (np.log(high) - np.log(low)) / (2 * 2.326)
        return np.clip(np.random.lognormal(mu, max(sg, 1e-9), size=size), low, high)
    if dist == "PERT":
        return _pert(low, mid, high, size)
    if dist == "PERT (low mode)":
        return _pert(low, low + 0.25 * span, high, size)
    if dist == "PERT (high mode)":
        return _pert(low, low + 0.75 * span, high, size)
    if dist == "Log-uniform" and low > 0:
        return np.exp(np.random.uniform(np.log(low), np.log(high), size=size))
    if dist == "Beta (2,2)":
        return low + np.random.beta(2.0, 2.0, size=size) * span
    if dist == "Discrete L/M/H (25/50/25)":
        return np.random.choice([low, mid, high], size=size, p=[0.25, 0.5, 0.25])
    if dist in ("Lognormal", "Log-uniform"):          # min <= 0: fall back to a sensible shape
        return np.clip(np.random.normal(mid, max(span / 6.0, 1e-9), size=size), low, high)
    return np.random.uniform(low, high, size=size)


class Ctx:
    """Run-wide settings shared by the well engines (replaces v4's module globals)."""

    def __init__(self, cfg, t):
        self.cfg = cfg
        self.t = t
        self.dt_days = float((t[1] - t[0]) * 365.25)
        self.slot_a = str(cfg.get("slot_strategy", "Option A")).startswith("Option A")
        self.uptime = float(cfg.get("production_uptime", 1.0))
        self.econ_limit = float(cfg.get("economic_limit", 0.0))

    def dist(self, name):
        return self.cfg.get(f"dist_{name}", "Uniform")


WI_SCHEMES = {
    "Peripheral (edge) flood": dict(
        pi_ratio=3.0, ea_factor=1.25, lag=1.0, tau=1.5, aquifer_loss=0.35,
        aquifer_overlap=0.60, coverage=0.75,
        note="Injectors on/below the OWC around the field edge. Few injectors, "
             "excellent sweep near the edge, slow response; interior of wide fields "
             "is reached late or not at all; some water is lost into the aquifer.",
    ),
    "Down-dip / bottom-water (gravity-stable)": dict(
        pi_ratio=3.0, ea_factor=1.30, lag=0.8, tau=1.2, aquifer_loss=0.30,
        aquifer_overlap=0.60, coverage=0.85,
        note="Injection down-dip in a dipping reservoir; gravity stabilises the front. "
             "Best sweep for steep dips with good vertical permeability.",
    ),
    "Direct line drive": dict(
        pi_ratio=1.0, ea_factor=0.79, lag=0.4, tau=0.6, aquifer_loss=0.05,
        aquifer_overlap=0.35, coverage=0.90,
        note="Rows of injectors facing rows of producers. Simple to implement, "
             "lower breakthrough sweep (~57% at M=1, d/a=1).",
    ),
    "Staggered line drive": dict(
        pi_ratio=1.0, ea_factor=1.11, lag=0.4, tau=0.6, aquifer_loss=0.05,
        aquifer_overlap=0.35, coverage=0.90,
        note="Line drive with offset rows; better sweep (~80% at M=1, d/a=1).",
    ),
    "5-spot pattern": dict(
        pi_ratio=1.0, ea_factor=1.00, lag=0.3, tau=0.5, aquifer_loss=0.03,
        aquifer_overlap=0.25, coverage=0.95,
        note="Classic 1:1 pattern. Fast response, high injection capacity, "
             "needs many injectors (~72% sweep at breakthrough, M=1).",
    ),
    "Inverted 7-spot pattern": dict(
        pi_ratio=2.0, ea_factor=1.03, lag=0.35, tau=0.5, aquifer_loss=0.03,
        aquifer_overlap=0.25, coverage=0.95,
        note="One injector per 2 producers. Good when injectivity is high relative to productivity.",
    ),
    "Inverted 9-spot pattern": dict(
        pi_ratio=3.0, ea_factor=0.73, lag=0.4, tau=0.6, aquifer_loss=0.03,
        aquifer_overlap=0.25, coverage=0.95,
        note="One injector per 3 producers. Flexible, easy to convert to line drive later; "
             "corner producers break through late.",
    ),
    "Dispersed / irregular (infill)": dict(
        pi_ratio=2.0, ea_factor=0.85, lag=0.5, tau=0.8, aquifer_loss=0.08,
        aquifer_overlap=0.30, coverage=0.80,
        note="Injectors placed where the geology allows (faulted / irregular fields, "
             "conversion of existing producers).",
    ),
    "Custom": dict(
        pi_ratio=2.0, ea_factor=1.00, lag=0.5, tau=0.7, aquifer_loss=0.05,
        aquifer_overlap=0.30, coverage=0.90,
        note="Define every parameter yourself.",
    ),
}
WI_SCHEME_NAMES = list(WI_SCHEMES.keys())
WI_SCHEME_SHORT = {
    "Peripheral (edge) flood": "Peripheral",
    "Down-dip / bottom-water (gravity-stable)": "Down-dip",
    "Direct line drive": "Direct line",
    "Staggered line drive": "Staggered line",
    "5-spot pattern": "5-spot",
    "Inverted 7-spot pattern": "Inv. 7-spot",
    "Inverted 9-spot pattern": "Inv. 9-spot",
    "Dispersed / irregular (infill)": "Dispersed",
    "Custom": "Custom",
}


def mobility_ratio(mu_o, mu_w, krw_end, kro_end):
    """End-point mobility ratio M = (krw/mu_w) / (kro/mu_o)."""
    return float((krw_end / max(mu_w, 1e-6)) / max(kro_end / max(mu_o, 1e-6), 1e-9))


def areal_sweep_bt_5spot(M):
    """Willhite (1986) fit of Craig's 5-spot areal sweep at breakthrough."""
    M = float(np.clip(M, 0.05, 20.0))
    ea = 0.54602036 + 0.03170817 / M + 0.30222997 / np.exp(M) - 0.00509693 * M
    return float(np.clip(ea, 0.30, 1.0))


def areal_sweep_bt(ea_factor, M):
    return float(np.clip(areal_sweep_bt_5spot(M) * ea_factor, 0.20, 0.98))


def injector_response(t_now, start, lag, tau):
    """Pressure/fill-up response of the producers to an injector (0..1)."""
    dt = t_now - start - lag
    if dt <= 0:
        return 0.0
    if tau <= 1e-6:
        return 1.0
    return float(1.0 - np.exp(-dt / tau))


class WaterfloodEngine:
    """Tracks the swept volume and incremental (injection-driven) oil of one scenario.

    Units: Mrb, Mstb, days. STOIIP in MMSTB.
    """

    def __init__(self, stoiip_mmstb, bo, bw, swi, sor, ev, ea_bt, coverage, wf_factor):
        self.bo = float(bo)
        self.bw = float(bw)
        self.vp = max(float(stoiip_mmstb) * 1000.0 * self.bo / max(1.0 - swi, 1e-6) * float(coverage), 1e-9)
        self.mov_frac = max(1.0 - swi - sor, 0.0)
        self.ev = float(ev)
        self.ea_bt = float(ea_bt)
        self.wf = float(np.clip(wf_factor, 0.0, 1.0))
        self.pvi_bt = max(self.ea_bt * self.ev * self.mov_frac, 1e-9)
        self.wi = 0.0          # cumulative effective injected water (Mrb)
        self.np_rb = 0.0       # cumulative incremental oil produced (Mrb)
        self.bt_time = None    # breakthrough time (years)

    def _ea(self, pvi):
        if pvi <= self.pvi_bt:
            return self.ea_bt
        return min(1.0, self.ea_bt + 0.633 * np.log10(pvi / self.pvi_bt))

    def _raw_displaced(self, wi):
        pvi = wi / self.vp
        if pvi <= self.pvi_bt:
            return wi
        return self.vp * self.mov_frac * self.ev * self._ea(pvi)

    def potential_oil(self, inj_rb_d, dt_days):
        """Max incremental oil rate (Mstb/d) that this step's injection can deliver."""
        wi_new = self.wi + inj_rb_d * dt_days
        target = self._raw_displaced(wi_new) * self.wf
        return max(0.0, target - self.np_rb) / dt_days / self.bo

    def commit(self, inj_rb_d, dt_days, oil_mstb_d, t_now):
        """Book the step. Returns injection-driven water production (Mstb/d)."""
        wi_old = self.wi
        wi_new = wi_old + inj_rb_d * dt_days
        d_raw = self._raw_displaced(wi_new) - self._raw_displaced(wi_old)
        water = 0.0
        if wi_new / self.vp > self.pvi_bt:
            if self.bt_time is None:
                self.bt_time = float(t_now)
            water = max(0.0, inj_rb_d * dt_days - d_raw) / dt_days / self.bw
        self.wi = wi_new
        self.np_rb += max(oil_mstb_d, 0.0) * self.bo * dt_days
        return water


def resolve_wf_config(base_cfg, scheme_name=None, n_producers=None, n_injectors=None):
    """Merge scheme preset (or the user's fine-tuned values) with fluid/reservoir inputs."""
    cfg = dict(base_cfg)
    scheme = scheme_name or base_cfg.get("scheme", "5-spot pattern")
    cfg["scheme"] = scheme
    preset = WI_SCHEMES.get(scheme, WI_SCHEMES["5-spot pattern"])
    overrides = base_cfg.get("overrides", {}) or {}
    use_ov = bool(base_cfg.get("custom")) and scheme == base_cfg.get("scheme")
    for k in ("pi_ratio", "ea_factor", "lag", "tau", "aquifer_loss", "aquifer_overlap", "coverage"):
        cfg[k] = float(overrides[k]) if (use_ov and k in overrides) else float(preset[k])
    if n_producers and n_injectors is not None:
        cfg["completeness"] = float(min(1.0, n_injectors * cfg["pi_ratio"] / max(n_producers, 1)))
    else:
        cfg["completeness"] = 1.0
    return cfg


class WaterfloodController:
    """Per-scenario water-injection logic shared by the WI and WI & GI engines."""

    def __init__(self, cfg, scenario, aquifer_support, injection_efficiency, max_wi_rate):
        self.cfg = cfg
        self.aq = float(aquifer_support)
        self.eff = float(injection_efficiency)
        self.max_wi = float(max_wi_rate)
        M = mobility_ratio(scenario["wf_muo"], cfg["muw"], cfg["krw"], cfg["kro"])
        self.M = M
        self.ea_bt = areal_sweep_bt(cfg["ea_factor"], M)
        wf_factor = 1.0 - self.aq * cfg["aquifer_overlap"]
        self.engine = WaterfloodEngine(
            stoiip_mmstb=scenario["stoiip"], bo=cfg["bo"], bw=cfg["bw"], swi=cfg["swi"],
            sor=cfg["sorw"], ev=scenario["wf_ev"], ea_bt=self.ea_bt,
            coverage=cfg["coverage"] * cfg.get("completeness", 1.0), wf_factor=wf_factor,
        )
        self.loss = float(np.clip(cfg["aquifer_loss"] * self.aq, 0.0, 0.95))
        self.prev_voidage_rb = 0.0

    def injection_step(self, i, t_now, inj_arrays, inj_starts, dt_days, gi_rb=0.0):
        """Applies VRR control + facility limit in place. Returns (surface Mstb/d, effective Mrb/d).
        gi_rb: reservoir volume of gas injected this step (Mrb/d) - counts toward the VRR target."""
        total = float(sum(a[i] for a in inj_arrays))
        if self.cfg.get("control", "").startswith("VRR") and total > 0:
            demand = max(0.0, max(0.0, self.cfg["vrr_target"] - self.aq) * self.prev_voidage_rb - gi_rb) / self.cfg["bw"]
            if total > demand:
                s = demand / total
                for a in inj_arrays:
                    a[i] *= s
                total = demand
        if total > self.max_wi and total > 0:
            s = self.max_wi / total
            for a in inj_arrays:
                a[i] *= s
            total = self.max_wi
        eff_rb = 0.0
        for a, st0 in zip(inj_arrays, inj_starts):
            if a[i] > 0:
                eff_rb += a[i] * injector_response(t_now, st0, self.cfg["lag"], self.cfg["tau"])
        eff_rb *= self.eff * (1.0 - self.loss) * self.cfg["bw"]
        return total, eff_rb


def apply_economic_limit(production, start, q_limit, t_arr):
    """Shut the well in permanently once its rate drops below q_limit. Returns end time or None."""
    if q_limit is None or q_limit <= 0:
        return None
    after = (t_arr > start) & (production < q_limit)
    if not np.any(after):
        return None
    idx = int(np.argmax(after))
    production[idx:] = 0.0
    return float(t_arr[idx])




def wf_base_cfg(cfg):
    """Build the waterflood config used by the controller from flat project keys."""
    out = _wf_flat(cfg)
    if is_coupled(cfg) or cfg.get("field_type") == "Oil Field with WI & GI":
        lk = pvt_lookup(cfg)
        pm = float(np.mean(cfg.get("initial_pressure_range", (3200, 4200))))
        out["bg"] = float(lk("bg", pm))
        if is_coupled(cfg):
            out.update(coupled_fluid_props(cfg, lk))
    return out


def _wf_flat(cfg):
    return dict(
        model=cfg.get("wi_model", "Pattern-based (physics-informed)"),
        scheme=cfg.get("wi_scheme", "Peripheral (edge) flood"),
        custom=bool(cfg.get("wi_custom", False)) or cfg.get("wi_scheme") == "Custom",
        overrides=dict(cfg.get("wi_overrides") or {}),
        control=cfg.get("wi_control", "Fixed rate per injector"),
        vrr_target=float(cfg.get("vrr_target", 1.0)),
        bo=float(cfg.get("wf_bo", 1.25)), bw=float(cfg.get("wf_bw", 1.01)),
        swi=float(cfg.get("wf_swi", 0.20)), sorw=float(cfg.get("wf_sorw", 0.25)),
        muo_range=tuple(cfg.get("wf_muo_range", (1.0, 3.0))), muw=float(cfg.get("wf_muw", 0.5)),
        krw=float(cfg.get("wf_krw", 0.30)), kro=float(cfg.get("wf_kro", 0.80)),
        ev_range=tuple(cfg.get("wf_ev_range", (0.55, 0.80))),
        bg=0.0,
    )


def is_pattern_model(cfg):
    return cfg.get("field_type") in ("Oil Field with WI", "Oil Field with WI & GI") and str(
        cfg.get("wi_model", "Pattern")).startswith("Pattern") and not is_reservoir_level(cfg)


def pvt_lookup(cfg):
    pmax = max(float(np.max(cfg.get("initial_pressure_range", (4000, 4000)))), 1000.0)
    return PV.PVTLookup(cfg, pmax=pmax)


def coupled_fluid_props(cfg, lk=None):
    """Waterflood inputs taken from the PVT + RelPerm modules (used when couple_pvt is on)."""
    lk = lk or pvt_lookup(cfg)
    rp = RP.params_from_cfg(cfg)
    pi_lo, pi_hi = (float(x) for x in cfg.get("initial_pressure_range", (3200, 4200)))
    pm = 0.5 * (pi_lo + pi_hi)
    pb = lk.pb or 14.7
    mu = sorted([float(lk("muo", pi_hi)), float(lk("muo", max(min(pi_lo, pm), pb)))])
    return dict(bo=float(lk("bo", pm)), bw=float(lk("bw", pm)), swi=float(rp["rp_swc"]), sorw=float(rp["rp_sorw"]),
                muo_range=(mu[0], max(mu[1], mu[0] + 1e-3)), muw=float(lk("muw", pm)),
                krw=float(rp["rp_krw_max"]), kro=float(rp["rp_kro_max"]))


# ----------------------------------------------------------------------------
# Basic building blocks
# ----------------------------------------------------------------------------
def arps_decline(t, qi, di, b):
    if np.isclose(b, 0):
        return qi * np.exp(-di * t)
    denominator = np.maximum(1 + b * di * t, 1e-6)
    return qi / denominator ** (1 / b)


def calculate_drilling_schedule(manual_schedule):
    """Spread each year's wells evenly through that year; years with 0 wells are skipped."""
    schedule, offset = [], 0
    for _year, wells in manual_schedule:
        wells = int(wells)
        if wells > 0:
            for w in range(wells):
                schedule.append(offset + w / wells)
        offset += 1
    return schedule


def time_axis(cfg):
    start = _to_date(cfg["project_start_date"])
    end = _to_date(cfg["project_end_date"])
    years = (end - start).days / 365.25
    n = max(2, int(np.ceil(years * 12)) + 1)
    return np.linspace(0, years, n), years


def _to_date(x):
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return datetime.strptime(str(x)[:10], "%Y-%m-%d").date()


def _slot_kill(active, i, values_at, slot_a):
    if slot_a:
        return 0
    return int(np.argmin([values_at(w, i) for w in active]))


# ----------------------------------------------------------------------------
# Engine 1: Oil / Gas primary depletion
# ----------------------------------------------------------------------------
def sim_primary(ctx, scenario, max_slots, diversify, degradation, max_rate):
    t, cfg = ctx.t, ctx.cfg
    num_wells = scenario["num_wells"]
    manual_starts = scenario.get("well_start_times")
    well_productions, well_schedule, active, killed = [], [], [], set()
    current_offset = 0.0
    if not diversify:
        rate = sample_range(scenario["initial_rate"], ctx.dist("initial_rate"))
        di = sample_range(scenario["decline_rate"], ctx.dist("decline")) / 100
        b = sample_range(scenario["b"], ctx.dist("arpsb"))
    for j in range(num_wells):
        if diversify:
            rate = sample_range(scenario["initial_rate"], ctx.dist("initial_rate"))
            di = sample_range(scenario["decline_rate"], ctx.dist("decline")) / 100
            b = sample_range(scenario["b"], ctx.dist("arpsb"))
        elif j > 0:
            rate *= degradation
        if manual_starts is not None:
            off = manual_starts[j] if j < len(manual_starts) else t[-1]
        elif j == 0:
            off = 0.0
        else:
            current_offset += sample_range(scenario["drilling_duration"], ctx.dist("drill")) / 365.25
            off = current_offset
        prod = arps_decline(t - off, rate, di, b) * ctx.uptime
        prod[t < off] = 0
        econ_end = apply_economic_limit(prod, off, ctx.econ_limit, t)
        well_productions.append(prod)
        well_schedule.append({"well": f"P{j+1}", "start": float(off),
                              "end": econ_end if econ_end is not None else float(t[-1]),
                              "rate": float(rate), "di": float(di), "b": float(b)})

    rec_k, cum_k = scenario.get("recoverable_k"), 0.0
    capped_steps = 0
    for i in range(len(t)):
        active = [w for w in active if well_schedule[w]["end"] >= t[i]]
        ready = [j for j in range(num_wells) if j not in killed and j not in active
                 and t[i] >= well_schedule[j]["start"] and well_schedule[j]["end"] >= t[i]]
        for j in ready:
            if len(active) >= max_slots:
                k = active.pop(_slot_kill(active, i, lambda w, ii: well_productions[w][ii], ctx.slot_a))
                killed.add(k)
                well_productions[k][i:] = 0.0
                well_schedule[k]["end"] = float(t[i])
            active.append(j)
        q = sum(well_productions[w][i] for w in active)
        if q > max_rate and q > 0:
            s = max_rate / q
            for w in active:
                well_productions[w][i] *= s
            q = max_rate
            capped_steps += 1
        if rec_k is not None and q > 0:
            rem = max(rec_k - cum_k, 0.0)
            if q * ctx.dt_days > rem:
                s = rem / (q * ctx.dt_days)
                for w in active:
                    well_productions[w][i] *= s
                q *= s
            cum_k += q * ctx.dt_days
    for j in killed:
        nz = np.where(well_productions[j] > 0)[0]
        well_schedule[j]["end"] = float(t[nz.max()]) if len(nz) else well_schedule[j]["start"]
    total = np.sum(well_productions, axis=0) if well_productions else np.zeros_like(t)
    return dict(oil=total, schedule=well_schedule, well_prod=well_productions,
                wi=[], gi=[], extras={"rate_capped_frac": capped_steps / len(t)})


# ----------------------------------------------------------------------------
# Engine 2: Oil + water injection, optionally + gas injection
# ----------------------------------------------------------------------------
def sim_injection(ctx, scenario, max_slots, diversify, degradation, max_rate, max_wi, max_gi=None):
    """Unified WI and WI & GI engine (gas part only when scenario has gas injectors)."""
    t = ctx.t
    n_p = scenario["num_producers"]
    n_w = scenario["num_water_injectors"]
    n_g = scenario.get("num_gas_injectors", 0)
    wf = scenario.get("wf_cfg")
    eff_w = scenario["water_injection_efficiency"]
    eff_g = scenario.get("gas_injection_efficiency", 0.0)

    w_rate = sample_range(scenario["water_injection_rate"], ctx.dist("wi_rate"))
    g_rate = sample_range(scenario["gas_injection_rate"], ctx.dist("gi_rate")) if n_g else 0.0
    aquifer = sample_range(scenario["aquifer_strength"], ctx.dist("aquifer"))
    w_life = sample_range(scenario["water_injection_life"], ctx.dist("wi_life"))
    g_life = sample_range(scenario["gas_injection_life"], ctx.dist("gi_life")) if n_g else 0.0
    vow = sample_range(scenario["value_of_water"], ctx.dist("vow"))
    vog = sample_range(scenario["value_of_gas"], ctx.dist("vog")) if n_g else 0.0
    if not diversify:
        rate = sample_range(scenario["initial_rate"], ctx.dist("initial_rate"))
        di = sample_range(scenario["decline_rate"], ctx.dist("decline")) / 100
        b = sample_range(scenario["b"], ctx.dist("arpsb"))

    prod_starts = scenario.get("producer_start_times") or [0] * n_p
    wi_starts = scenario.get("water_injector_start_times") or [0] * n_w
    gi_starts = scenario.get("gas_injector_start_times") or [0] * n_g
    P, W, G, sched = [], [], [], []
    for j in range(n_p):
        if diversify:
            rate = sample_range(scenario["initial_rate"], ctx.dist("initial_rate"))
            di = sample_range(scenario["decline_rate"], ctx.dist("decline")) / 100
            b = sample_range(scenario["b"], ctx.dist("arpsb"))
        elif j > 0:
            rate *= degradation
        off = prod_starts[j] if j < len(prod_starts) else t[-1]
        prod = arps_decline(t - off, rate, di, b) * ctx.uptime
        prod[t < off] = 0
        econ_end = apply_economic_limit(prod, off, ctx.econ_limit, t)
        P.append(prod)
        sched.append({"well": f"P{j+1}", "start": float(off),
                      "end": econ_end if econ_end is not None else float(t[-1]),
                      "rate": float(rate), "di": float(di), "b": float(b)})
    for j in range(n_w):
        if diversify:
            w_rate = sample_range(scenario["water_injection_rate"], ctx.dist("wi_rate"))
        elif j > 0:
            w_rate *= degradation
        w_life = sample_range(scenario["water_injection_life"], ctx.dist("wi_life"))
        off = wi_starts[j] if j < len(wi_starts) else t[-1]
        inj = np.full_like(t, w_rate)
        inj[t < off] = 0
        inj[t > off + w_life] = 0
        W.append(inj)
        sched.append({"well": f"WI{j+1}", "start": float(off), "end": float(off + w_life), "rate": float(w_rate)})
    for j in range(n_g):
        if diversify:
            g_rate = sample_range(scenario["gas_injection_rate"], ctx.dist("gi_rate"))
        elif j > 0:
            g_rate *= degradation
        g_life = sample_range(scenario["gas_injection_life"], ctx.dist("gi_life"))
        off = gi_starts[j] if j < len(gi_starts) else t[-1]
        inj = np.full_like(t, g_rate)
        inj[t < off] = 0
        inj[t > off + g_life] = 0
        G.append(inj)
        sched.append({"well": f"GI{j+1}", "start": float(off), "end": float(off + g_life), "rate": float(g_rate)})

    def val(w, i):
        if w < n_p:
            return P[w][i]
        if w < n_p + n_w:
            return W[w - n_p][i]
        return G[w - n_p - n_w][i]

    def zero_from(w, i):
        if w < n_p:
            P[w][i:] = 0.0
        elif w < n_p + n_w:
            W[w - n_p][i:] = 0.0
        else:
            G[w - n_p - n_w][i:] = 0.0

    ctrl = WaterfloodController(wf, scenario, aquifer, eff_w, max_wi) if wf is not None else None
    T = len(t)
    oil, wi_tot, gi_tot = np.zeros(T), np.zeros(T), np.zeros(T)
    wp, eff_rb, wf_oil = np.zeros(T), np.zeros(T), np.zeros(T)
    rec_k, cum_k, capped = scenario.get("recoverable_k"), 0.0, 0
    active, killed = [], set()
    n_all = n_p + n_w + n_g
    for i in range(T):
        active = [w for w in active if sched[w]["end"] >= t[i]]
        ready = [j for j in range(n_all) if j not in killed and j not in active
                 and t[i] >= sched[j]["start"] and sched[j]["end"] >= t[i]]
        for j in ready:
            if len(active) >= max_slots:
                k = active.pop(_slot_kill(active, i, val, ctx.slot_a))
                killed.add(k)
                zero_from(k, i)
                sched[k]["end"] = float(t[i])
            active.append(j)
        ap = [w for w in active if w < n_p]
        aw = [w for w in active if n_p <= w < n_p + n_w]
        ag = [w for w in active if w >= n_p + n_w]
        for k in range(n_w):
            if k + n_p not in aw:
                W[k][i] = 0.0
        for k in range(n_g):
            if k + n_p + n_w not in ag:
                G[k][i] = 0.0
        base = sum(P[w][i] for w in ap)
        q_w = sum(W[w - n_p][i] for w in aw)
        q_g = sum(G[w - n_p - n_w][i] for w in ag)
        if ctrl is not None:
            q_w, eff_rb[i] = ctrl.injection_step(i, t[i], [W[w - n_p] for w in aw],
                                                 [sched[w]["start"] for w in aw], ctx.dt_days,
                                                 gi_rb=min(q_g, max_gi if max_gi is not None else q_g) * 1000.0 * wf.get("bg", 0.0))
        elif q_w > max_wi and q_w > 0:
            s = max_wi / q_w
            for w in aw:
                W[w - n_p][i] *= s
            q_w = max_wi
        if n_g and max_gi is not None and q_g > max_gi and q_g > 0:
            s = max_gi / q_g
            for w in ag:
                G[w - n_p - n_w][i] *= s
            q_g = max_gi

        up_w = up_g = 0.0
        if ap:
            if ctrl is None:
                if base > 0:
                    up_w = aquifer * q_w * eff_w * vow
                    eff_rb[i] = q_w
            else:
                up_w = ctrl.engine.potential_oil(eff_rb[i], ctx.dt_days) * ctx.uptime
            if n_g and (base > 0):
                up_g = q_g * eff_g * vog
        uplift = up_w + up_g
        if uplift > 0 and ap:
            br = np.array([P[w][i] for w in ap], dtype=float)
            bs = br.sum()
            wts = br / bs if bs > 0 else np.full(len(ap), 1.0 / len(ap))
            for w, wt in zip(ap, wts):
                P[w][i] += uplift * wt
        q = sum(P[w][i] for w in ap)
        if q > max_rate and q > 0:
            s = max_rate / q
            for w in ap:
                P[w][i] *= s
            q = max_rate
            capped += 1
        if rec_k is not None and q > 0:
            rem = max(rec_k - cum_k, 0.0)
            if q * ctx.dt_days > rem:
                s = rem / (q * ctx.dt_days)
                for w in ap:
                    P[w][i] *= s
                q *= s
        cum_k += q * ctx.dt_days
        if ctrl is not None:
            realised = max(0.0, q - min(base, q))
            share = float(np.clip(up_w / uplift, 0, 1)) if uplift > 0 else 1.0
            wp[i] = ctrl.engine.commit(eff_rb[i], ctx.dt_days, realised * share, t[i])
            wf_oil[i] = realised * share
            ctrl.prev_voidage_rb = q * wf["bo"] + wp[i] * wf["bw"]
        oil[i], wi_tot[i], gi_tot[i] = q, q_w, q_g

    extras = {
        "water_production": wp, "effective_injection_rb": eff_rb, "incremental_wf_oil": wf_oil,
        "aquifer_support": float(aquifer),
        "breakthrough_time": ctrl.engine.bt_time if ctrl else None,
        "mobility_ratio": ctrl.M if ctrl else None,
        "ea_bt": ctrl.ea_bt if ctrl else None,
        "completeness": wf.get("completeness") if wf else None,
        "rate_capped_frac": capped / T,
    }
    return dict(oil=oil, schedule=sched, well_prod=P, wi=W, gi=G, extras=extras)


# ----------------------------------------------------------------------------
# Engine 3: Reservoir level (plateau - decline tank profile)
# ----------------------------------------------------------------------------
def plateau_profile(t, dt_days, q_plateau, ramp_yr, plateau_frac, eur_k, b):
    """Field rate: linear ramp-up, plateau until plateau_frac x EUR is produced, then Arps decline sized so
    that the remaining volume integrates to the EUR (Mstb/d or MMscf/d; EUR in Mstb or MMscf)."""
    q = np.zeros(len(t))
    cum, phase, t_dec, di = 0.0, 0, 0.0, 0.0
    b = float(np.clip(b, 0.0, 0.95))
    for i, ti in enumerate(t):
        if cum >= eur_k or q_plateau <= 0:
            break
        if phase == 0:
            qi = q_plateau * min(1.0, ti / ramp_yr) if ramp_yr > 1e-6 else q_plateau
            if ti >= ramp_yr:
                phase = 1
        if phase == 1:
            qi = q_plateau
            if cum >= plateau_frac * eur_k:
                phase, t_dec = 2, ti
                rem = max(eur_k - cum, 1e-6)
                di = q_plateau / ((1.0 - b) * rem)          # 1/day
        if phase == 2:
            tau = (ti - t_dec) * 365.25
            qi = q_plateau * np.exp(-di * tau) if b < 1e-6 else q_plateau / (1.0 + b * di * tau) ** (1.0 / b)
        qi = min(qi, max(eur_k - cum, 0.0) / dt_days)
        q[i] = qi
        cum += qi * dt_days
    return q, di * 365.25


def plateau_multi(t, dt_days, res_list, cap):
    """Several reservoirs through one facility. Each reservoir follows ramp-up -> plateau -> decline from its own
    start; when the sum exceeds the facility cap every reservoir is cut back pro rata (volumes are booked after the cut)."""
    R = len(res_list)
    q = np.zeros((R, len(t)))
    cum = np.zeros(R)
    phase = np.zeros(R, dtype=int)
    t_dec = np.zeros(R)
    di = np.zeros(R)
    for i, ti in enumerate(t):
        pot = np.zeros(R)
        for r, rs in enumerate(res_list):
            tl = ti - rs["start"]
            if tl < 0 or cum[r] >= rs["eur"] or rs["q_pl"] <= 0:
                continue
            b = float(np.clip(rs["b"], 0.0, 0.95))
            if phase[r] == 0:
                qi = rs["q_pl"] * min(1.0, tl / rs["ramp"]) if rs["ramp"] > 1e-6 else rs["q_pl"]
                if tl >= rs["ramp"]:
                    phase[r] = 1
            if phase[r] == 1:
                qi = rs["q_pl"]
                if cum[r] >= rs["plfrac"] * rs["eur"]:
                    phase[r], t_dec[r] = 2, tl
                    di[r] = rs["q_pl"] / ((1.0 - b) * max(rs["eur"] - cum[r], 1e-6))
            if phase[r] == 2:
                tau = (tl - t_dec[r]) * 365.25
                qi = rs["q_pl"] * np.exp(-di[r] * tau) if b < 1e-6 else rs["q_pl"] / (1.0 + b * di[r] * tau) ** (1.0 / b)
            pot[r] = min(qi, max(rs["eur"] - cum[r], 0.0) / dt_days)
        tot = pot.sum()
        if tot > cap > 0:
            pot *= cap / tot
        q[:, i] = pot
        cum += pot * dt_days
    return q, di * 365.25


def sim_reservoir(ctx, sc, max_slots, diversify, degradation, max_rate, max_wi=None, max_gi=None):
    """Reservoir-level forecast. Wells only carry timing and cost; the field profile is a plateau-decline."""
    t, cfg, dt = ctx.t, ctx.cfg, ctx.dt_days
    res_profiles = None
    if sc.get("res_list"):
        rl = []
        for r in sc["res_list"]:
            eur_r = r["rf"] * r["inplace"] * 1000.0
            if r.get("rec_k") is not None:
                eur_r = min(eur_r, r["rec_k"])
            rl.append(dict(q_pl=min(r["plateau"], max_rate) * ctx.uptime, eur=eur_r, ramp=r["ramp"], plfrac=r["plfrac"],
                           b=r["b"], start=r["start"]))
        qr, dis = plateau_multi(t, dt, rl, max_rate * ctx.uptime)
        field = qr.sum(axis=0)
        res_profiles = {r["name"]: qr[k] for k, r in enumerate(sc["res_list"])}
        q_pl = float(sum(r_["q_pl"] for r_ in rl))
        eur_k = float(sum(r_["eur"] for r_ in rl))
        di_yr = float(np.mean(dis)) if len(dis) else 0.0
        sc_b = float(np.mean([r["b"] for r in sc["res_list"]]))
    else:
        q_pl = min(sc["res_plateau"], max_rate) * ctx.uptime
        eur_k = sc["res_rf"] * sc["stoiip"] * 1000.0
        if sc.get("recoverable_k") is not None:
            eur_k = min(eur_k, sc["recoverable_k"])
        field, di_yr = plateau_profile(t, dt, q_pl, sc["res_ramp"], sc["res_plfrac"], eur_k, sc["res_b"])
        sc_b = sc["res_b"]
    # producers (timing only)
    if "num_producers" in sc:
        starts = list(sc.get("producer_start_times") or [0.0])
    elif sc.get("well_start_times") is not None:
        starts = list(sc["well_start_times"])
    else:
        starts, off = [], 0.0
        for j in range(sc["num_wells"]):
            if j > 0:
                off += sample_range(sc["drilling_duration"], ctx.dist("drill")) / 365.25
            starts.append(off)
    starts = starts[:max(int(max_slots), 1)]
    online = np.array([(t >= s0) for s0 in starts], dtype=float) if starts else np.ones((1, len(t)))
    n_on = online.sum(axis=0)
    field = np.where(n_on > 0, field, 0.0)
    share = np.where(n_on > 0, 1.0 / np.maximum(n_on, 1), 0.0)
    well_prod = [field * online[j] * share for j in range(len(online))]
    sched = [{"well": f"P{j+1}", "start": float(s0), "end": float(t[-1]), "rate": float(q_pl / max(len(starts), 1)),
              "di": float(di_yr), "b": float(sc_b)} for j, s0 in enumerate(starts)]
    W, G = [], []
    aquifer = 0.0
    if "num_water_injectors" in sc:
        aquifer = float(sample_range(sc["aquifer_strength"], ctx.dist("aquifer")))
        bo, bw = float(cfg.get("wf_bo", 1.25)), float(cfg.get("wf_bw", 1.01))
        bg = float(sc.get("bg_inj", 0.0))
        for j, s0 in enumerate(sc.get("water_injector_start_times") or []):
            r = sample_range(sc["water_injection_rate"], ctx.dist("wi_rate"))
            life = sample_range(sc["water_injection_life"], ctx.dist("wi_life"))
            W.append(np.where((t >= s0) & (t <= s0 + life), r, 0.0))
            sched.append({"well": f"WI{j+1}", "start": float(s0), "end": float(s0 + life), "rate": float(r)})
        for j, s0 in enumerate(sc.get("gas_injector_start_times") or [] if sc.get("num_gas_injectors") else []):
            r = sample_range(sc["gas_injection_rate"], ctx.dist("gi_rate"))
            life = sample_range(sc["gas_injection_life"], ctx.dist("gi_life"))
            G.append(np.where((t >= s0) & (t <= s0 + life), r, 0.0))
            sched.append({"well": f"GI{j+1}", "start": float(s0), "end": float(s0 + life), "rate": float(r)})
        if G:
            gt = np.sum(G, axis=0)
            if max_gi is not None:
                s_ = np.where(gt > max_gi, max_gi / np.maximum(gt, 1e-12), 1.0)
                G = [g * s_ for g in G]
        if W:
            wt = np.sum(W, axis=0)
            target = wt.copy()
            if str(cfg.get("wi_control", "")).startswith("VRR"):
                gi_rb = (np.sum(G, axis=0) if G else 0.0) * 1000.0 * bg
                demand = np.maximum(float(cfg.get("vrr_target", 1.0)) * field * bo - gi_rb, 0.0) / bw
                target = np.minimum(wt, demand)
            if max_wi is not None:
                target = np.minimum(target, max_wi)
            s_ = np.where(wt > 0, target / np.maximum(wt, 1e-12), 0.0)
            W = [w * s_ for w in W]
    capped = float(np.mean(field >= max_rate * ctx.uptime * 0.999))
    z = np.zeros(len(t))
    extras = {"water_production": z.copy(), "effective_injection_rb": z.copy(), "incremental_wf_oil": z.copy(),
              "aquifer_support": aquifer, "breakthrough_time": None, "mobility_ratio": None, "ea_bt": None,
              "completeness": None, "rate_capped_frac": capped, "plateau_rate": q_pl, "eur": eur_k / 1000.0,
              "res_profiles": res_profiles}
    return dict(oil=field, schedule=sched, well_prod=well_prod, wi=W, gi=G, extras=extras)


# ----------------------------------------------------------------------------
# Scenario generation + Monte Carlo driver
# ----------------------------------------------------------------------------
def _is_wi(cfg):
    return cfg["field_type"] in ("Oil Field with WI", "Oil Field with WI & GI")


def build_scenarios(cfg, t, years):
    ft = cfg["field_type"]
    n = int(cfg["simulation_number"])
    wf_base = wf_base_cfg(cfg) if is_pattern_model(cfg) else None
    res_level = is_reservoir_level(cfg)
    res_rows = selected_reservoirs(cfg) if res_level else []
    coupled = is_coupled(cfg)
    bg_inj = 0.0
    if res_level and ft == "Oil Field with WI & GI":
        bg_inj = float(pvt_lookup(cfg)("bg", float(np.mean(cfg["initial_pressure_range"]))))
    scenarios = []
    for _ in range(n):
        sc = {"initial_rate": cfg["initial_rate"], "decline_rate": cfg["yearly_decline"], "b": cfg["arps_b"]}
        if ft in ("Oil Field", "Gas Field"):
            if cfg.get("adjust_schedule"):
                st_ = calculate_drilling_schedule(cfg["manual_schedule"])
                sc.update(num_wells=len(st_), well_start_times=st_, drilling_duration=None)
            else:
                lo, hi = cfg["num_producers"]
                sc.update(num_wells=int(np.random.randint(lo, hi + 1)), well_start_times=None,
                          drilling_duration=cfg["drilling_duration"])
            sc["incremental_factor"] = float(sample_range(cfg["incremental_factor"], cfg.get("dist_incremental", "Uniform")))
        else:
            ps = calculate_drilling_schedule(cfg["manual_producer_schedule"])
            ws = calculate_drilling_schedule(cfg["manual_injector_schedule"])
            sc.update(num_producers=len(ps), producer_start_times=ps,
                      num_water_injectors=len(ws), water_injector_start_times=ws,
                      water_injection_rate=cfg["water_injection_rate"],
                      water_injection_efficiency=cfg["water_injection_efficiency"],
                      aquifer_strength=cfg["aquifer_strength_range"],
                      water_injection_life=cfg["water_injection_well_life"],
                      value_of_water=cfg["value_of_water"],
                      gas_injection_rate=(10.0, 10.0), gas_injection_life=(1, 1), value_of_gas=(0.0, 0.0),
                      drilling_duration=None)
            sc["incremental_factor"] = float(sample_range(cfg["incremental_factor"], cfg.get("dist_incremental", "Uniform")))
            if ft == "Oil Field with WI & GI":
                gs = calculate_drilling_schedule(cfg["manual_gas_injector_schedule"])
                sc.update(num_gas_injectors=len(gs), gas_injector_start_times=gs,
                          gas_injection_rate=cfg["gas_injection_rate"],
                          gas_injection_efficiency=cfg["gas_injection_efficiency"],
                          gas_injection_life=cfg["gas_injection_well_life"],
                          value_of_gas=cfg["value_of_gas"])
        if ft == "Gas Field":
            sc["stoiip"] = float(sample_range(cfg["ogiip_range"], cfg.get("dist_ogiip", "Uniform")))
            sc["recoverable_k"] = sc["stoiip"] * cfg["gas_recovery_factor"] * 1000.0 if cfg.get("enforce_volume_cap", True) else None
        else:
            sc["stoiip"] = float(sample_range(cfg["stoiip_range"], cfg.get("dist_stoiip", "Uniform")))
            sc["recoverable_k"] = sc["stoiip"] * (1.0 - cfg["residual_oil_fraction"]) * 1000.0 if cfg.get("enforce_volume_cap", True) else None
        sc["initial_pressure"] = float(sample_range(cfg["initial_pressure_range"], cfg.get("dist_initial_pressure", "Uniform")))
        if res_level and res_rows:
            gas = ft == "Gas Field"
            lst = []
            for row in res_rows:
                inpl = float(sample_range((row["inplace_min"], row["inplace_max"]), cfg.get("dist_stoiip", "Uniform")))
                rec = None
                if cfg.get("enforce_volume_cap", True):
                    rec = inpl * (cfg["gas_recovery_factor"] if gas else (1.0 - cfg["residual_oil_fraction"])) * 1000.0
                lst.append(dict(name=row["name"], inplace=inpl, rec_k=rec,
                                plateau=float(sample_range((row["plateau_min"], row["plateau_max"]), cfg.get("dist_res_plateau", "Uniform"))),
                                rf=float(sample_range((row["rf_min"], row["rf_max"]), cfg.get("dist_res_rf", "Uniform"))),
                                ramp=float(row["ramp"]), plfrac=float(row["plfrac"]), b=float(row["b"]), start=float(row["start"])))
            sc["res_list"] = lst
            sc["stoiip"] = float(sum(r["inplace"] for r in lst))
            sc["recoverable_k"] = (float(sum(r["rec_k"] for r in lst)) if cfg.get("enforce_volume_cap", True) else None)
            sc["bg_inj"] = bg_inj
        elif res_level:
            gas = ft == "Gas Field"
            sc["res_plateau"] = float(sample_range(cfg["res_plateau_gas" if gas else "res_plateau_oil"], cfg.get("dist_res_plateau", "Uniform")))
            sc["res_rf"] = float(sample_range(cfg["res_rf_gas" if gas else "res_rf_oil"], cfg.get("dist_res_rf", "Uniform")))
            sc["res_ramp"] = float(sample_range(cfg["res_ramp"], cfg.get("dist_res_ramp", "Uniform")))
            sc["res_plfrac"] = float(sample_range(cfg["res_plfrac"], cfg.get("dist_res_plfrac", "Uniform")))
            sc["res_b"] = float(sample_range(cfg["res_b"], cfg.get("dist_res_b", "Uniform")))
            sc["bg_inj"] = bg_inj
        if coupled:
            sc["cp_evol"] = float(sample_range(cfg.get("cp_evol_range", (0.5, 0.8)), cfg.get("dist_cp_evol", "Uniform")))
            sc["cp_aq"] = float(sample_range(cfg.get("cp_aq_range", (0.0, 0.2)), cfg.get("dist_cp_aq", "Uniform")))
        if wf_base is not None:
            sc["wf_cfg"] = resolve_wf_config(wf_base, None, sc["num_producers"], sc["num_water_injectors"])
            sc["wf_ev"] = float(sample_range(wf_base["ev_range"], cfg.get("dist_ev", "Uniform")))
            sc["wf_muo"] = float(sample_range(wf_base["muo_range"], cfg.get("dist_muo", "Uniform")))
        scenarios.append(sc)
    return scenarios


def simulate_one(ctx, sc):
    cfg = ctx.cfg
    common = (int(cfg["max_slots"]), bool(cfg.get("diversify_assumptions")), float(cfg["degradation_factor"]),
              float(cfg["maximum_rate"]))
    if is_reservoir_level(cfg):
        max_gi = float(cfg.get("maximum_gin_rate", 1e12)) if cfg["field_type"] == "Oil Field with WI & GI" else None
        return sim_reservoir(ctx, sc, *common, float(cfg.get("maximum_win_rate", 1e12)), max_gi)
    if cfg["field_type"] in ("Oil Field", "Gas Field"):
        return sim_primary(ctx, sc, *common)
    max_gi = float(cfg.get("maximum_gin_rate", 1e12)) if cfg["field_type"] == "Oil Field with WI & GI" else None
    return sim_injection(ctx, sc, *common, float(cfg["maximum_win_rate"]), max_gi)


def _count_active(sched, t, prefix=None):
    st_ = np.array([w["start"] for w in sched if prefix is None or _kind(w["well"]) == prefix])
    en_ = np.array([w["end"] for w in sched if prefix is None or _kind(w["well"]) == prefix])
    if len(st_) == 0:
        return np.zeros(len(t))
    return ((st_[None, :] <= t[:, None]) & (en_[None, :] >= t[:, None])).sum(axis=1)


def _kind(name):
    name = str(name)
    if name.startswith("WI"):
        return "WI"
    if name.startswith("GI"):
        return "GI"
    return "P"


def run_monte_carlo(cfg, progress=None):
    t0 = time.time()
    t, years = time_axis(cfg)
    seed = int(cfg.get("random_seed", 42))
    if seed > 0:
        np.random.seed(seed)
    ctx = Ctx(cfg, t)
    scenarios = build_scenarios(cfg, t, years)
    runs = []
    n = len(scenarios)
    for k, sc in enumerate(scenarios):
        runs.append(simulate_one(ctx, sc))
        if progress and (k % max(1, n // 50) == 0 or k == n - 1):
            progress((k + 1) / n)
    res = {"cfg": dict(cfg), "t": t, "years": years, "dt_days": ctx.dt_days, "scenarios": scenarios, "runs": runs}
    res.update(summarize(res))
    res["runtime_s"] = time.time() - t0
    return res


# ----------------------------------------------------------------------------
# Post-processing
# ----------------------------------------------------------------------------
def pct(data, axis=0):
    """Returns (P90, P50, P10) in petroleum convention (P90 = low case = 10th percentile)."""
    a = np.asarray(data, dtype=float)
    if a.size == 0:
        return 0.0, 0.0, 0.0
    p = np.percentile(a, [10, 50, 90], axis=axis)
    return p[0], p[1], p[2]


def summarize(res):
    cfg, t, dt, runs, scen = res["cfg"], res["t"], res["dt_days"], res["runs"], res["scenarios"]
    prod = np.array([r["oil"] for r in runs])
    cum = np.cumsum(prod * dt, axis=1) / 1000.0
    incr = cum * np.array([s.get("incremental_factor", 1.0) for s in scen])[:, None]
    out = {"prod": prod, "cum": cum, "incr": incr}
    out["wells_total"] = np.array([_count_active(r["schedule"], t) for r in runs])
    out["wells_P"] = np.array([_count_active(r["schedule"], t, "P") for r in runs])
    out["wells_WI"] = np.array([_count_active(r["schedule"], t, "WI") for r in runs])
    out["wells_GI"] = np.array([_count_active(r["schedule"], t, "GI") for r in runs])
    out["wi_total"] = np.array([np.sum(r["wi"], axis=0) if len(r["wi"]) else np.zeros_like(t) for r in runs])
    out["gi_total"] = np.array([np.sum(r["gi"], axis=0) if len(r["gi"]) else np.zeros_like(t) for r in runs])
    out["wp_total"] = np.array([r["extras"].get("water_production", np.zeros_like(t)) for r in runs])
    out["wf_oil"] = np.array([r["extras"].get("incremental_wf_oil", np.zeros_like(t)) for r in runs])
    if runs and runs[0]["extras"].get("res_profiles"):
        names = list(runs[0]["extras"]["res_profiles"].keys())
        out["res_prod"] = {n: np.array([r["extras"]["res_profiles"][n] for r in runs]) for n in names}

    final_incr = incr[:, -1]
    p90, p50, p10 = pct(final_incr)
    out["final_incr_p"] = (p90, p50, p10)
    out["p_index"] = {lab: int(np.argmin(np.abs(final_incr - v))) for lab, v in zip(("P90", "P50", "P10"), (p90, p50, p10))}
    out["peak"] = prod.max(axis=1)
    out["peak_time"] = t[prod.argmax(axis=1)]

    # pressure & recovery factor (same STOIIP / Pi the scenario was run with)
    stoiip = np.array([s["stoiip"] for s in scen])
    pi = np.array([s["initial_pressure"] for s in scen])
    pattern = is_pattern_model(cfg)
    coupled = is_coupled(cfg)
    gas_field = cfg["field_type"] == "Gas Field"
    bo = float(cfg.get("wf_bo", 1.0)) if (pattern or is_reservoir_level(cfg)) else 1.0
    bw = float(cfg.get("wf_bw", 1.0)) if (pattern or is_reservoir_level(cfg)) else 1.0
    cum_inj = np.cumsum(out["wi_total"] * dt, axis=1) / 1000.0          # MMstb
    cum_gi = np.cumsum(out["gi_total"] * dt, axis=1)                    # MMscf
    lk = pvt_lookup(cfg) if (coupled or cfg["field_type"] == "Oil Field with WI & GI") else None
    if coupled:
        out.update(_coupled_fluids(cfg, res, out, cum, stoiip, pi, cum_inj, cum_gi, lk))
        pres = out["pressure"]
    elif _is_wi(cfg):
        cum_wp = np.cumsum(out["wp_total"] * dt, axis=1) / 1000.0
        aq = np.array([r["extras"]["aquifer_support"] for r in runs])[:, None]
        bg_i = float(lk("bg", float(np.mean(pi)))) if lk is not None else 0.0
        net = cum * bo + cum_wp * bw - cum_inj * bw - cum_gi * bg_i - aq * cum * bo
        pres = np.clip(pi[:, None] * (1.0 - net / (stoiip[:, None] * bo)), 0.0, 1.2 * pi[:, None])
    else:
        pres = pi[:, None] - (cum / stoiip[:, None]) * pi[:, None]
    out["pressure"] = pres
    if _is_wi(cfg):
        out.update(_vrr(cfg, out, pres, lk, bo, bw))
    out["rf"] = cum / stoiip[:, None]
    out["stoiip"] = stoiip
    out["rate_capped_frac"] = np.array([r["extras"].get("rate_capped_frac", 0.0) for r in runs])
    if cfg["field_type"] == "Gas Field":
        rec = stoiip * cfg["gas_recovery_factor"]
    else:
        rec = stoiip * (1 - cfg["residual_oil_fraction"])
    out["recoverable"] = rec
    out["volume_capped_share"] = float(np.mean(cum[:, -1] >= rec * 0.999)) if cfg.get("enforce_volume_cap", True) else 0.0
    return out


def _coupled_fluids(cfg, res, out, cum, stoiip, pi, cum_inj, cum_gi, lk):
    """PVT + RelPerm coupling: water cut from Buckley-Leverett, pressure + GOR from material balance."""
    dt, runs, scen = res["dt_days"], res["runs"], res["scenarios"]
    prod = out["prod"]
    if cfg["field_type"] == "Gas Field":
        aq = np.array([s.get("cp_aq", 0.0) for s in scen])
        pres = MB.forward_gas(stoiip, cum, pi, lk, aq)
        z = lk("z", pres)
        return {"pressure": pres, "z_t": z, "bg_t": lk("bg", pres)}
    rp = RP.params_from_cfg(cfg)
    pm = float(np.mean(pi))
    bl = RP.buckley_leverett(rp, float(lk("muo", pm)), float(lk("muw", pm)))
    evol = np.array([s.get("cp_evol", 0.6) for s in scen])[:, None]
    ed = cum / np.maximum(stoiip[:, None] * evol, 1e-9)
    wct = RP.layered_wc_table(bl, rp["rp_swc"], float(cfg.get("rp_vdp", 0.7)))
    fw = np.clip(RP.water_cut_layered(ed, wct), 0.0, 0.98)
    wp_rate = np.minimum(prod * fw / (1.0 - fw), float(cfg.get("cp_max_water", 1e12)))
    fw = np.where(prod + wp_rate > 0, wp_rate / np.maximum(prod + wp_rate, 1e-12), fw)
    cum_wp = np.cumsum(wp_rate * dt, axis=1) / 1000.0
    if _is_wi(cfg):
        aq = np.array([r["extras"]["aquifer_support"] for r in runs])
    else:
        aq = np.array([s.get("cp_aq", 0.0) for s in scen])
    fwd = MB.forward_oil(stoiip, cum, cum_wp, cum_inj, cum_gi, pi, lk, rp, aq=aq,
                         m=float(cfg.get("cp_gascap_m", 0.0)), cf=float(cfg.get("pvt_cf", 4e-6)), cw=float(cfg.get("pvt_cw", 3e-6)))
    gor = fwd["gor"]
    return {"pressure": fwd["pressure"], "pb": float(lk.pb or 0.0), "wp_total": wp_rate, "wc": fw, "gor": gor, "gas_rate": prod * gor / 1000.0,
            "sg": fwd["sg"], "bl": bl, "wc_table": wct, "bo_t": lk("bo", fwd["pressure"]), "rs_t": lk("rs", fwd["pressure"]),
            "bg_t": lk("bg", fwd["pressure"])}


def _vrr(cfg, out, pres, lk, bo, bw):
    """Instantaneous and cumulative voidage replacement ratio (water + gas injection, reservoir barrels)."""
    q_o, q_w, q_wi, q_gi = out["prod"], out["wp_total"], out["wi_total"], out["gi_total"]
    if "bo_t" in out:
        bo_t, rs_t, bg_t = out["bo_t"], out["rs_t"], out["bg_t"]
        q_g = out["gas_rate"]
        free = np.maximum(q_g - q_o * rs_t / 1000.0, 0.0) * 1000.0 * bg_t
        bw_t = lk("bw", pres)
    else:
        bo_t = bo
        bw_t = bw
        bg_t = lk("bg", np.maximum(pres, 14.7)) if lk is not None else 0.0
        free = 0.0
    void = q_o * bo_t + q_w * bw_t + free
    inj_w = q_wi * bw_t
    inj_g = q_gi * 1000.0 * bg_t
    with np.errstate(divide="ignore", invalid="ignore"):
        inst = np.where(void > 1e-9, (inj_w + inj_g) / void, np.nan)
        cv = np.cumsum(void, axis=1)
        cum_v = np.where(cv > 1e-9, np.cumsum(inj_w + inj_g, axis=1) / cv, np.nan)
        cum_vw = np.where(cv > 1e-9, np.cumsum(inj_w, axis=1) / cv, np.nan)
    return {"vrr_inst": inst, "vrr_cum": cum_v, "vrr_cum_water": cum_vw, "voidage_rb": void, "inj_w_rb": inj_w,
            "inj_g_rb": inj_g}


def annualize(profile, months=12):
    """Average rate per 12-step block (v4 semantics)."""
    profile = np.asarray(profile)
    return np.array([profile[i:i + months].sum() / min(months, len(profile) - i) for i in range(0, len(profile), months)])


def year_end(profile, t):
    n_years = int(np.floor(t[-1] + 1e-9))
    return np.array([profile[max(np.searchsorted(t, y + 1e-9, side="right") - 1, 0)] for y in range(1, n_years + 1)])


# ----------------------------------------------------------------------------
# Type curves (water cut / GOR / CGR / WGR)
# ----------------------------------------------------------------------------
def normalize_cum(cum):
    cum = np.asarray(cum, dtype=float)
    d = cum.max(axis=1, keepdims=True)
    return cum / np.where(d > 0, d, 1.0)


def interp_type_curve(norm_cum, x, y, left=0.0, right=None):
    right = np.max(y) if right is None else right
    return np.array([np.interp(s, x, y, left=left, right=right) for s in norm_cum])


# ----------------------------------------------------------------------------
# Economics
# ----------------------------------------------------------------------------
def irr(cashflows):
    cf = np.asarray(cashflows, dtype=float)
    if not (np.any(cf < 0) and np.any(cf > 0)):
        return None
    f = lambda r: np.sum(cf / (1 + r) ** np.arange(len(cf)))
    lo, hi = -0.99, 10.0
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def payback(cumulative):
    c = np.asarray(cumulative)
    if not np.any(c >= 0):
        return None
    k = int(np.argmax(c >= 0))
    if k == 0:
        return 0.0
    return k - 1 + (0 - c[k - 1]) / (c[k] - c[k - 1])


def scenario_cashflow(res, idx, econ):
    """Yearly cash flow (MM$) of one simulated scenario. Index 0 = up-front CAPEX."""
    t, dt, run = res["t"], res["dt_days"], res["runs"][idx]
    n_y = int(np.ceil(t[-1] - 1e-9)) or 1
    yi = np.clip(np.floor(t).astype(int), 0, n_y - 1)
    vol = np.bincount(yi, weights=run["oil"] * dt, minlength=n_y) / 1000.0  # MMstb or Bcf
    inj = np.bincount(yi, weights=res["wi_total"][idx] * dt, minlength=n_y) / 1000.0
    wp = np.bincount(yi, weights=res["wp_total"][idx] * dt, minlength=n_y) / 1000.0
    wells = np.zeros(n_y)
    n_prod = np.zeros(n_y, dtype=int)
    n_inj = np.zeros(n_y, dtype=int)
    for w in run["schedule"]:
        y = min(int(w["start"]), n_y - 1)
        if _kind(w["well"]) == "P":
            wells[y] += econ["drilling_cost"]
            n_prod[y] += 1
        else:
            wells[y] += econ.get("injector_cost", econ["drilling_cost"])
            n_inj[y] += 1
    # MM$ = (MMstb x USD/bbl) for oil, (Bcf x USD/Mscf) for gas - same convention as v4 (rate x price x 365 / 1000)
    revenue = vol * econ["price"]
    opex = vol * econ["opex"]
    royalty = revenue * econ.get("royalty", 0.0)
    water = inj * econ.get("wi_cost", 0.0) + wp * econ.get("water_handling", 0.0)
    cf = revenue - royalty - opex - water - wells
    return {"years": np.arange(1, n_y + 1), "volume": vol, "revenue": revenue, "opex": opex, "royalty": royalty,
            "water_cost": water, "well_capex": wells, "cash": np.concatenate([[-econ["capex"]], cf]),
            "producers": n_prod, "injectors": n_inj}


def npv(cash, rate):
    return float(np.sum(np.asarray(cash) / (1 + rate) ** np.arange(len(cash))))


def economics_all(res, econ):
    """NPV / IRR / payback for every scenario + the P90/P50/P10 representative scenarios."""
    r = econ["discount"]
    npvs, irrs = [], []
    for k in range(len(res["runs"])):
        cfk = scenario_cashflow(res, k, econ)["cash"]
        npvs.append(npv(cfk, r))
        irrs.append(irr(cfk))
    cases = {}
    for lab, idx in res["p_index"].items():
        c = scenario_cashflow(res, idx, econ)
        cash = c["cash"]
        disc = cash / (1 + r) ** np.arange(len(cash))
        c.update(cum_cash=np.cumsum(cash), cum_disc=np.cumsum(disc), npv=float(disc.sum()), irr=irr(cash),
                 spp=payback(np.cumsum(cash)), dpp=payback(np.cumsum(disc)), index=idx)
        cases[lab] = c
    return {"npv": np.array(npvs), "irr": np.array([np.nan if x is None else x for x in irrs]), "cases": cases}


# ----------------------------------------------------------------------------
# Tornado (v4 proxy model, kept as-is)
# ----------------------------------------------------------------------------
def tornado_proxy(base, ranges):
    def f(p):
        v = (p["num_producers"] * p["initial_rate"] * p["incremental_factor"]
             * ((1 - p["yearly_decline"] / 100) ** (p.get("drilling_duration", 365.25) / 365.25))
             * (1 + 0.1 * p["b"]))
        if "water_injection_rate" in p:
            v *= 1 + 0.05 * p["water_injection_rate"]
        if "gas_injection_rate" in p:
            v *= 1 + 0.05 * p["gas_injection_rate"]
        return v
    b0 = f(base)
    out = {}
    for k, (lo, hi) in ranges.items():
        out[k] = {"downside": f({**base, k: lo}) - b0, "upside": f({**base, k: hi}) - b0}
    return out, b0


# ----------------------------------------------------------------------------
# Injection scheme comparison (common random numbers)
# ----------------------------------------------------------------------------
def compare_schemes(res, schemes, n_sims, scale_injectors, econ=None, progress=None):
    cfg = res["cfg"]
    t = res["t"]
    ctx = Ctx(cfg, t)
    base = wf_base_cfg(cfg)
    seed = int(cfg.get("random_seed", 42)) or 12345
    rows, p50_profiles = [], {}
    pseudo = {"t": t, "dt_days": ctx.dt_days, "cfg": cfg}
    scen = res["scenarios"][: int(min(n_sims, len(res["scenarios"])))]
    for s_i, name in enumerate(schemes):
        np.random.seed(seed)
        pi_ratio = resolve_wf_config(base, name)["pi_ratio"]
        prof, cum_e, incr_e, wf_e, inj_e, bt, ninj, wc, npvs = [], [], [], [], [], [], [], [], []
        for sc in scen:
            sc2 = dict(sc)
            n_p = sc["num_producers"]
            orig = np.asarray(sc.get("water_injector_start_times") or [0.0], dtype=float)
            if scale_injectors:
                n_i = int(max(1, np.ceil(n_p / pi_ratio)))
                starts = list(np.quantile(orig, np.linspace(0, 1, n_i)))
            else:
                n_i, starts = sc["num_water_injectors"], list(orig)
            sc2.update(num_water_injectors=n_i, water_injector_start_times=starts,
                       wf_cfg=resolve_wf_config(base, name, n_p, n_i))
            r = simulate_one(ctx, sc2)
            c = np.cumsum(r["oil"] * ctx.dt_days) / 1000.0
            prof.append(r["oil"])
            cum_e.append(c[-1])
            incr_e.append(c[-1] * sc.get("incremental_factor", 1.0))
            wf_e.append(r["extras"]["incremental_wf_oil"].sum() * ctx.dt_days / 1000.0)
            inj_e.append(np.sum(r["wi"]) * ctx.dt_days / 1000.0 if len(r["wi"]) else 0.0)
            bt.append(r["extras"]["breakthrough_time"] if r["extras"]["breakthrough_time"] is not None else np.nan)
            ninj.append(n_i)
            tl = r["oil"][-1] + r["extras"]["water_production"][-1]
            wc.append(r["extras"]["water_production"][-1] / tl if tl > 0 else 0.0)
            if econ:
                pseudo.update(runs=[r], wi_total=[np.sum(r["wi"], axis=0) if len(r["wi"]) else np.zeros_like(t)],
                              wp_total=[r["extras"]["water_production"]])
                npvs.append(npv(scenario_cashflow(pseudo, 0, econ)["cash"], econ["discount"]))
        p50_profiles[name] = np.percentile(np.array(prof), 50, axis=0)
        inj_m = float(np.median(inj_e))
        row = {
            "Scheme": WI_SCHEME_SHORT.get(name, name), "scheme_full": name,
            "Injectors": int(np.median(ninj)),
            "Cum P90": float(np.percentile(cum_e, 10)), "Cum P50": float(np.percentile(cum_e, 50)),
            "Cum P10": float(np.percentile(cum_e, 90)),
            "Incremental P50": float(np.percentile(incr_e, 50)),
            "WF oil P50": float(np.median(wf_e)),
            "Peak P50": float(p50_profiles[name].max()),
            "Water inj P50": inj_m,
            "Oil/water": float(np.median(wf_e)) / inj_m if inj_m > 0 else 0.0,
            "WF oil / injector": float(np.median(wf_e)) / max(np.median(ninj), 1),
            "BT P50 (yr)": float(np.nanmedian(bt)) if np.any(~np.isnan(bt)) else np.nan,
            "Final WC P50": float(np.median(wc)),
        }
        if econ:
            row.update({"NPV P90": float(np.percentile(npvs, 10)), "NPV P50": float(np.percentile(npvs, 50)),
                        "NPV P10": float(np.percentile(npvs, 90))})
        rows.append(row)
        if progress:
            progress((s_i + 1) / len(schemes))
    return rows, p50_profiles
