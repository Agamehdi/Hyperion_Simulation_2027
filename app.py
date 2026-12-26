"""
HYPERION v5.2 - Probabilistic production forecasting studio.
Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import zipfile
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from hyperion import charts as C
from hyperion import engine as E
from hyperion import mbal as MB
from hyperion import pvt as PV
from hyperion import relperm as RP
from hyperion import ui

st.set_page_config(page_title="Hyperion · Forecasting Studio", page_icon="🛢️", layout="wide",
                   initial_sidebar_state="expanded")
_ss0 = st.session_state
_c0 = _ss0.get("cfg", {})
DARK = bool(_ss0.get("wc_dark_mode", _c0.get("dark_mode", False)))
if ui.apply_theme(DARK):
    st.rerun()
ui.inject_css(DARK)
C.set_theme(dark=DARK,
            classic=str(_ss0.get("wt_profile_style", _c0.get("profile_style", "Classic"))).startswith("Classic"),
            years=str(_ss0.get("wt_x_axis", _c0.get("x_axis", "Years"))).startswith("Years"))
PLOT_CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}

# =============================================================================
# Defaults (same as v4)
# =============================================================================
SLOT_OPTIONS = ["Option A – kill oldest wells", "Option B – keep top-rate wells"]
DEFAULTS = {
    "field_type": "Oil Field", "project_start_date": "2027-01-01", "project_end_date": "2035-01-01",
    "input_mode": "Slicers", "max_slots": 500, "slot_strategy": SLOT_OPTIONS[0],
    "random_seed": 42, "production_uptime": 1.0, "economic_limit": 0.0, "enforce_volume_cap": True,
    "initial_pressure_range": (3200, 4200),
    "maximum_rate": 100.0, "maximum_win_rate": 100.0, "maximum_gin_rate": 100.0,
    "stoiip_range": (500, 1000), "residual_oil_fraction": 0.2, "ogiip_range": (500, 1000), "gas_recovery_factor": 0.7,
    "degradation_factor": 0.98, "diversify_assumptions": False,
    "adjust_schedule": False, "manual_schedule": [[y, 5] for y in range(1, 6)],
    "num_producers": (10, 20), "drilling_duration": (60, 90),
    "manual_producer_schedule": [[y, 5] for y in range(1, 6)],
    "manual_injector_schedule": [[y, 3] for y in range(1, 4)],
    "manual_gas_injector_schedule": [[y, 3] for y in range(1, 4)],
    "water_injection_rate": (1.0, 10.0), "value_of_water": (0.3, 0.5), "aquifer_strength_range": (0.3, 0.5),
    "water_injection_well_life": (20, 25), "water_injection_efficiency": 0.5,
    "gas_injection_rate": (10.0, 50.0), "value_of_gas": (0.3, 0.5), "gas_injection_well_life": (5, 15),
    "gas_injection_efficiency": 0.5,
    "initial_rate_oil": (0.8, 3.2), "initial_rate_gas": (10.0, 50.0),
    "incremental_factor": (0.3, 0.9), "yearly_decline": (10, 45), "arps_b": (0.0, 0.5), "simulation_number": 1000,
    "wi_model": "Pattern-based (physics-informed)", "wi_scheme": "Peripheral (edge) flood", "wi_custom": False,
    "wi_overrides": {}, "wi_control": "Fixed rate per injector", "vrr_target": 1.0,
    "wf_bo": 1.25, "wf_bw": 1.01, "wf_swi": 0.20, "wf_sorw": 0.25, "wf_muo_range": (1.0, 3.0), "wf_muw": 0.5,
    "wf_krw": 0.30, "wf_kro": 0.80, "wf_ev_range": (0.55, 0.80),
    "calculate_tornado": True, "calculate_water_cut": False, "calculate_gor": False, "calculate_cgr": False,
    "calculate_wgr": False, "calculate_economics": True, "export_csvs": True,
    "econ_price_oil": 70.0, "econ_price_gas": 3.0, "econ_opex_oil": 10.0, "econ_opex_gas": 0.5,
    "econ_discount": 10.0, "econ_capex": 1000.0, "econ_drill": 10.0, "econ_royalty": 0.0,
    "econ_inj_cost": 10.0, "econ_wi_cost": 0.5, "econ_water_handling": 1.0,
    # v5.1
    "forecast_level": "Well level",
    "res_plateau_oil": (40.0, 80.0), "res_plateau_gas": (50.0, 90.0), "res_rf_oil": (0.25, 0.40), "res_rf_gas": (0.60, 0.80),
    "res_ramp": (0.5, 1.5), "res_plfrac": (0.25, 0.45), "res_b": (0.0, 0.5),
    "res_multi": False, "res_run": "All active together",
    "res_table": [
        {"name": "Nahr Umr", "active": True, "inplace_min": 300.0, "inplace_max": 600.0, "plateau_min": 20.0, "plateau_max": 40.0,
         "rf_min": 0.20, "rf_max": 0.35, "ramp": 1.0, "plfrac": 0.35, "b": 0.3, "start": 0.0},
        {"name": "Main Pay", "active": True, "inplace_min": 500.0, "inplace_max": 1000.0, "plateau_min": 40.0, "plateau_max": 70.0,
         "rf_min": 0.25, "rf_max": 0.40, "ramp": 1.0, "plfrac": 0.40, "b": 0.3, "start": 1.0},
    ],
    "couple_pvt": False, "cp_evol_range": (0.30, 0.60), "cp_aq_range": (0.0, 0.2), "cp_gascap_m": 0.0, "cp_max_water": 200.0,
    "dark_mode": False, "profile_style": "Classic (realizations)", "x_axis": "Years from start",
}
DEFAULTS.update(PV.PVT_DEFAULTS)
DEFAULTS.update(RP.RP_DEFAULTS)
DIST_PARAMS = [("initial_pressure", "Initial pressure"), ("stoiip", "STOIIP / reservoir in-place"), ("ogiip", "OGIIP"),
               ("initial_rate", "Initial rate"), ("incremental", "Incremental factor"), ("decline", "Decline"),
               ("arpsb", "Arps b"), ("drill", "Drilling duration per well"), ("aquifer", "Aquifer strength"),
               ("wi_rate", "WI rate"), ("wi_life", "Water injector life"), ("vow", "Value of water"),
               ("ev", "Vertical sweep Ev"), ("muo", "Oil viscosity"), ("gi_rate", "GI rate"), ("gi_life", "Gas injector life"),
               ("vog", "Value of gas"), ("res_plateau", "Plateau rate"), ("res_rf", "Recovery factor (reservoir level)"),
               ("res_ramp", "Ramp-up time"), ("res_plfrac", "Plateau end (× EUR)"), ("res_b", "Decline b after plateau"),
               ("cp_evol", "Water-contacted share of STOIIP"), ("cp_aq", "Aquifer support (coupling)")]
for _k, _ in DIST_PARAMS:
    DEFAULTS[f"dist_{_k}"] = "Uniform"
# keys that do not change the simulation (live post-processing)
LIVE_KEYS = {k for k in DEFAULTS if k.startswith(("econ_", "calculate_", "export_"))} | {
    "input_mode", "dark_mode", "profile_style", "x_axis"}
PVT_KEYS = {k for k in DEFAULTS if k.startswith(("pvt_", "rp_", "cp_"))}
FIELD_ICONS = {"Oil Field": "🛢️", "Gas Field": "🔥", "Oil Field with WI": "💧", "Oil Field with WI & GI": "💧🔥"}

# =============================================================================
# State
# =============================================================================
ss = st.session_state
if "cfg" not in ss:
    ss.cfg = copy.deepcopy(DEFAULTS)
    ss.project_name = "New project"
    ss.results = None
    ss.results_hash = None
    ss.cmp = None
CFG = ss.cfg


def _clear_widgets():
    for k in list(ss.keys()):
        if str(k).startswith(("ws_", "wn_", "wr_", "wc_", "wt_", "we_", "wd_", "wx_")):
            del ss[k]


def load_project(data: dict):
    params = data.get("parameters", data)
    cfg = copy.deepcopy(DEFAULTS)
    for k, v in params.items():
        if k in ("initial_rate",):
            continue
        cfg[k] = v
    ft = cfg.get("field_type", "Oil Field")
    if "initial_rate" in params:  # v3/v4 file: one key shared by oil/gas
        cfg["initial_rate_gas" if ft == "Gas Field" else "initial_rate_oil"] = tuple(params["initial_rate"])
    if cfg.get("slot_strategy") not in SLOT_OPTIONS:
        cfg["slot_strategy"] = SLOT_OPTIONS[0]
    for k in ("manual_schedule", "manual_producer_schedule", "manual_injector_schedule", "manual_gas_injector_schedule"):
        if not cfg.get(k):
            cfg[k] = copy.deepcopy(DEFAULTS[k])
    for k in ("num_producers", "drilling_duration"):
        if not cfg.get(k):
            cfg[k] = DEFAULTS[k]
    if not cfg.get("wi_overrides"):
        cfg["wi_overrides"] = {}
    ss.cfg = cfg
    ss.project_name = data.get("project_name", "Loaded project")
    ss.results, ss.results_hash, ss.cmp = None, None, None
    _clear_widgets()


def sim_cfg(cfg):
    """Config handed to the engine (adds the derived keys)."""
    c = {k: v for k, v in cfg.items()}
    c["initial_rate"] = tuple(cfg["initial_rate_gas"] if cfg["field_type"] == "Gas Field" else cfg["initial_rate_oil"])
    return c


def cfg_hash(cfg):
    """Hash of everything that changes the simulation. PVT / RelPerm inputs only count when they feed the run."""
    pvt_used = cfg.get("couple_pvt") or cfg.get("field_type") == "Oil Field with WI & GI"
    sub = {k: v for k, v in cfg.items() if k not in LIVE_KEYS and (pvt_used or k not in PVT_KEYS)}
    if not str(cfg.get("forecast_level", "Well level")).startswith("Reservoir"):
        sub = {k: v for k, v in sub.items() if not k.startswith("res_")}
    blob = json.dumps(sub, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def econ_inputs(cfg):
    gas = cfg["field_type"] == "Gas Field"
    wi = cfg["field_type"] in ("Oil Field with WI", "Oil Field with WI & GI")
    return dict(price=cfg["econ_price_gas" if gas else "econ_price_oil"], opex=cfg["econ_opex_gas" if gas else "econ_opex_oil"],
                discount=cfg["econ_discount"] / 100.0, capex=cfg["econ_capex"], drilling_cost=cfg["econ_drill"],
                royalty=cfg["econ_royalty"] / 100.0, injector_cost=cfg["econ_inj_cost"] if wi else cfg["econ_drill"],
                wi_cost=cfg["econ_wi_cost"] if wi else 0.0, water_handling=cfg["econ_water_handling"] if wi else 0.0)


# =============================================================================
# Widget helpers (Slicers vs Manual entry, values live in ss.cfg)
# =============================================================================
def _manual():
    return CFG.get("input_mode", "Slicers") == "Manual entry"


def _cast(v, like):
    return int(round(v)) if isinstance(like, int) else float(v)


def num(label, key, lo, hi, step, help=None, fmt=None, box=st):
    v = CFG.get(key, DEFAULTS.get(key))
    v = _cast(min(max(v, lo), hi), step)
    lo, hi = _cast(lo, step), _cast(hi, step)
    if _manual():
        out = box.number_input(label, lo, hi, v, step, key=f"wn_{key}", help=help, format=fmt)
    else:
        out = box.slider(label, lo, hi, v, step, key=f"ws_{key}", help=help, format=fmt)
    CFG[key] = out
    return out


def rng(label, key, lo, hi, step, help=None, fmt=None, box=st):
    v = CFG.get(key, DEFAULTS.get(key))
    a, b = (_cast(min(max(x, lo), hi), step) for x in v)
    lo, hi = _cast(lo, step), _cast(hi, step)
    if _manual():
        c1, c2 = box.columns(2)
        a = c1.number_input(f"{label} · min", lo, hi, a, step, key=f"wn_{key}_lo", help=help, format=fmt)
        b = c2.number_input(f"{label} · max", lo, hi, b, step, key=f"wn_{key}_hi", format=fmt)
        if a > b:
            box.error(f"{label}: min > max")
        out = (a, b)
    else:
        out = tuple(box.slider(label, lo, hi, (a, b), step, key=f"wr_{key}", help=help, format=fmt))
    CFG[key] = out
    return out


def chk(label, key, help=None, box=st):
    CFG[key] = box.toggle(label, value=bool(CFG.get(key, DEFAULTS.get(key))), key=f"wc_{key}", help=help)
    return CFG[key]


def choice(label, key, options, help=None, box=st, horizontal=True, radio=True):
    v = CFG.get(key, DEFAULTS.get(key))
    idx = options.index(v) if v in options else 0
    if radio:
        CFG[key] = box.radio(label, options, index=idx, key=f"wt_{key}", help=help, horizontal=horizontal)
    else:
        CFG[key] = box.selectbox(label, options, index=idx, key=f"wt_{key}", help=help)
    return CFG[key]


def fnum(label, key, help=None, box=st, step=None, minv=None, maxv=None):
    CFG[key] = box.number_input(label, value=float(CFG.get(key, DEFAULTS.get(key))), key=f"we_{key}", help=help,
                                step=step, min_value=minv, max_value=maxv)
    return CFG[key]


def schedule_editor(columns, keys, editor_key, box=st):
    """One table: Year | Producers | Water injectors | Gas injectors."""
    years = sorted({int(y) for k in keys for y, _ in CFG[k]} or {1})
    data = {"Year": list(range(1, max(years) + 1))}
    for col, k in zip(columns, keys):
        d = {int(y): int(w) for y, w in CFG[k]}
        data[col] = [d.get(y, 0) for y in data["Year"]]
    df = pd.DataFrame(data)
    cc = {"Year": st.column_config.NumberColumn("Year", disabled=True, width="small")}
    for col in columns:
        cc[col] = st.column_config.NumberColumn(col, min_value=0, step=1, format="%d")
    edited = box.data_editor(df, num_rows="dynamic", hide_index=True, key=f"wd_{editor_key}", column_config=cc,
                             width="stretch")
    edited = edited.fillna(0)
    edited["Year"] = np.arange(1, len(edited) + 1)
    for col, k in zip(columns, keys):
        CFG[k] = [[int(y), int(w)] for y, w in zip(edited["Year"], edited[col].astype(int))]
    return edited


# =============================================================================
# Sidebar: brand, project, field type, run
# =============================================================================
with st.sidebar:
    st.markdown("<div class='brand'>HYPERION</div><div class='brand-sub'>Forecasting Studio · v5.2</div>",
                unsafe_allow_html=True)
    st.write("")
    ss.project_name = st.text_input("Project name", value=ss.project_name, key="wx_project_name")

    st.markdown("**Field type**")
    ft_opts = E.FIELD_TYPES
    CFG["field_type"] = st.radio("Field type", ft_opts, index=ft_opts.index(CFG.get("field_type", "Oil Field")),
                                 format_func=lambda x: f"{FIELD_ICONS[x]}  {x}", key="wt_field_type",
                                 label_visibility="collapsed")
    FT = CFG["field_type"]
    IS_GAS = FT == "Gas Field"
    IS_WI = FT in ("Oil Field with WI", "Oil Field with WI & GI")
    IS_GI = FT == "Oil Field with WI & GI"

    st.write("")
    run_clicked = st.button("▶  Run simulation", type="primary", width="stretch")
    status_box = st.container(height=34, border=False)   # fixed height: a changing status never moves the page
    if st.button("↺  Reset parameters", width="stretch", key="wx_reset",
                 help="Every input back to its default value. Project name, field type and appearance are kept."):
        _keep = {k: CFG.get(k) for k in ("field_type", "dark_mode", "profile_style", "x_axis")}
        _name, _r, _h = ss.project_name, ss.results, ss.results_hash
        load_project({"project_name": _name, "parameters": _keep})
        ss.results, ss.results_hash = _r, _h   # keep the last results on screen; the badge shows they are stale
        ss.mb_match = None
        st.toast("All parameters reset to defaults", icon="🔄")
        st.rerun()

    st.markdown("---")
    with st.expander("🎨  Appearance", expanded=False):
        CFG["dark_mode"] = st.toggle("🌙 Dark mode", value=bool(CFG.get("dark_mode", False)), key="wc_dark_mode",
                                     help="White background is the default. Dark mode is kept as an option.")
        choice("Profile chart style", "profile_style", ["Classic (realizations)", "Modern (bands)"], horizontal=False,
               help="Classic: every realization in a light colour with P90 / P50 / P10 lines and peak labels.")
        choice("Time axis", "x_axis", ["Years from start", "Calendar dates"], horizontal=False)

    with st.expander("📂  Open project", expanded=False):
        up = st.file_uploader("Project file (.json, v3/v4/v5)", type=["json"], key="wx_upload")
        if up is not None and st.button("Load project", width="stretch"):
            try:
                load_project(json.load(up))
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read project: {exc}")
        if st.button("Reset to defaults", width="stretch"):
            load_project({"project_name": "New project", "parameters": {}})
            st.rerun()

    payload = {"project_name": ss.project_name, "app": "Hyperion v5", "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "parameters": json.loads(json.dumps(CFG, default=list))}
    fname = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in ss.project_name).strip("_") or "Hyperion_Project"
    with st.expander("💾  Save project", expanded=False):
        st.download_button("Download project (.json)", json.dumps(payload, indent=2).encode(), f"{fname}.json",
                           "application/json", width="stretch")
        server_path = st.text_input("…or save on the server (folder)", value=os.getcwd(), key="wx_server_path")
        if st.button("Save to server", width="stretch"):
            try:
                os.makedirs(server_path, exist_ok=True)
                with open(os.path.join(server_path, f"{fname}.json"), "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2)
                st.success(f"Saved to {os.path.join(server_path, fname)}.json")
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
    st.caption("Inputs live in **⚙️ Setup**. Economics, fluids and tornado update live, without re-running.")

# =============================================================================
# Hero (rendered at the end of the script, when every input of this run is known)
# =============================================================================
HERO = st.container()   # filled at the end of the run; a container (unlike st.empty) is never blanked mid-run
RES = ss.results
start_date = E._to_date(CFG["project_start_date"])


def cur(key):
    """Current value of a toggle even before its widget is drawn in this run."""
    return bool(ss.get(f"wc_{key}", CFG.get(key)))


RES_LEVEL = str(ss.get("wt_forecast_level", CFG.get("forecast_level", "Well level"))).startswith("Reservoir")
COUPLED = cur("couple_pvt")
tab_names = ["⚙️ Setup", "📊 Overview", "🛢️ Production", "🏗️ Wells"]
if IS_WI:
    tab_names.append("💧 Injection & VRR")
fluids_on = ((not IS_GAS and (cur("calculate_water_cut") or cur("calculate_gor"))) or (IS_GAS and (cur("calculate_cgr") or cur("calculate_wgr")))
             or COUPLED)
if fluids_on:
    tab_names.append("🌊 Fluids")
tab_names += ["🧪 PVT", "📈 Rel Perm", "⚖️ Material Balance", "🎲 Uncertainty", "💰 Economics", "📤 Export", "📖 Guide"]
NEEDS_RESULTS = [n for n in tab_names if n not in ("⚙️ Setup", "🧪 PVT", "📈 Rel Perm", "⚖️ Material Balance", "📖 Guide")]
TABS = dict(zip(tab_names, st.tabs(tab_names)))

UNIT_RATE = "MMscf/d" if IS_GAS else "Mstb/d"
UNIT_VOL = "Bcf" if IS_GAS else "MMSTB"
PCOL = C.GAS if IS_GAS else C.OIL
PROD_NAME = "Gas" if IS_GAS else "Oil"

# =============================================================================
# SETUP
# =============================================================================
with TABS["⚙️ Setup"]:
    with st.container(border=True):
        l1, l2 = st.columns([1.2, 2.4])
        with l1:
            choice("Forecast level", "forecast_level", E.LEVELS,
                   help="Well level: every well has its own Arps decline. Reservoir level: one field profile "
                        "(ramp-up → plateau → decline) sized from the recoverable volume.")
        with l2:
            if RES_LEVEL:
                ui.insight("🏔️ <b>Reservoir level</b>: the field rate is a plateau–decline profile driven by in-place volume × "
                           "recovery factor. Wells only set timing and cost. Per-well Arps inputs are not used.", C.ACCENT)
            else:
                ui.insight("🛢️ <b>Well level</b>: every producer follows its own Arps decline; the field profile is the sum of "
                           "wells after slot, facility and volume limits.", C.OIL)
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1.container(border=True):
        ui.section("🗓️", "Timeline & facilities", "Project window, slots and plant limits")
        d1, d2 = st.columns(2)
        sd = d1.date_input("Start date", E._to_date(CFG["project_start_date"]), key="wx_start",
                           min_value=date(1950, 1, 1), max_value=date(2100, 12, 31))
        ed = d2.date_input("End date", E._to_date(CFG["project_end_date"]), key="wx_end",
                           min_value=date(1950, 1, 2), max_value=date(2100, 12, 31))
        CFG["project_start_date"], CFG["project_end_date"] = sd.isoformat(), ed.isoformat()
        num("Max well slots", "max_slots", 10, 1000, 1)
        choice("When slots are full", "slot_strategy", SLOT_OPTIONS, horizontal=False,
               help="A: drop the oldest well. B: keep the highest-rate wells.")
        num(f"Max {PROD_NAME.lower()} rate ({UNIT_RATE})", "maximum_rate", 10.0, 200.0, 0.1)
        if IS_WI:
            num("Max water injection (Mstb/d)", "maximum_win_rate", 10.0, 200.0, 0.1)
        if IS_GI:
            num("Max gas injection (MMscf/d)", "maximum_gin_rate", 10.0, 250.0, 0.1)
        num("Production uptime", "production_uptime", 0.5, 1.0, 0.01, help="Availability; typical 0.90-0.97.")
    with c2.container(border=True):
        ui.section("🪨", "Volumes & reservoir", "In-place, recovery limits and pressure")
        rng("Initial reservoir pressure (psia)", "initial_pressure_range", 1000, 10000, 1)
        if IS_GAS:
            rng("OGIIP (Bcf)", "ogiip_range", 100, 10000, 1)
            num("Gas recovery factor", "gas_recovery_factor", 0.1, 0.9, 0.01)
        else:
            rng("STOIIP (MMSTB)", "stoiip_range", 100, 10000, 1)
            num("Residual oil fraction", "residual_oil_fraction", 0.0, 0.5, 0.01)
        chk("Cap cumulative at recoverable volume", "enforce_volume_cap",
            help="Oil: STOIIP×(1−residual). Gas: OGIIP×RF. Sampled per scenario.")
    with c3.container(border=True):
        ui.section("🎲", "Monte Carlo", "Runs, reproducibility, input style")
        num("Number of simulations", "simulation_number", 100, 10000, 100)
        CFG["random_seed"] = int(st.number_input("Random seed (0 = random)", 0, 2**31 - 1, int(CFG["random_seed"]),
                                                 key="we_random_seed"))
        old_mode = CFG.get("input_mode", "Slicers")
        choice("Input style", "input_mode", ["Slicers", "Manual entry"])
        chk("Diversify every well", "diversify_assumptions", help="Sample rate/decline/b per well instead of per scenario.")
        with st.popover("Probability distributions", width="stretch"):
            st.caption("Every range input is sampled per scenario with the distribution chosen here.")
            show = {"initial_pressure"}
            show |= {"ogiip"} if IS_GAS else {"stoiip"}
            if RES_LEVEL:
                show |= {"res_plateau", "res_rf", "res_ramp", "res_plfrac", "res_b", "incremental"}
            else:
                show |= {"initial_rate", "incremental", "decline", "arpsb"}
                if not IS_WI and not CFG.get("adjust_schedule"):
                    show |= {"drill"}
            if IS_WI:
                show |= {"aquifer", "wi_rate", "wi_life", "vow", "ev", "muo"}
            if IS_GI:
                show |= {"gi_rate", "gi_life", "vog"}
            if cur("couple_pvt"):
                show |= {"cp_evol"} if not IS_GAS else set()
                show |= {"cp_aq"} if (IS_GAS or not IS_WI) else set()
            labs = [(k, lab) for k, lab in DIST_PARAMS if k in show]
            d1, d2 = st.columns(2)
            for i_, (k, lab) in enumerate(labs):
                choice(lab, f"dist_{k}", E.DIST_OPTIONS, radio=False, box=d1 if i_ % 2 == 0 else d2)
            st.markdown("---")
            pv1, pv2 = st.columns([1, 1.4])
            pk = pv1.selectbox("Preview shape", E.DIST_OPTIONS, key="wx_dist_prev")
            pv1.caption(E.DIST_HELP.get(pk, ""))
            _rs = np.random.get_state()
            np.random.seed(1)
            smp = E.sample_range((1.0, 10.0), pk, size=20000)
            np.random.set_state(_rs)
            pv2.plotly_chart(C.histogram(smp, C.ACCENT, f"{pk} on a 1 – 10 range", "", height=230, bins=50),
                             width="stretch", config={"staticPlot": True}, key="pc_dist_prev")

    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1.container(border=True):
        ui.section("🏗️", "Wells & drilling", "Schedule, degradation and economic limit")
        if IS_WI:
            cols = ["Producers", "Water injectors"] + (["Gas injectors"] if IS_GI else [])
            keys = ["manual_producer_schedule", "manual_injector_schedule"] + (["manual_gas_injector_schedule"] if IS_GI else [])
            ed_df = schedule_editor(cols, keys, f"sched_{FT}")
            tot = {c: int(ed_df[c].sum()) for c in cols}
            ui.chips([f"{c}: {v}" for c, v in tot.items()])
        else:
            mode = st.segmented_control("Drilling schedule", ["Random (range)", "Manual by year"],
                                        default="Manual by year" if CFG["adjust_schedule"] else "Random (range)",
                                        key="wx_sched_mode") or "Random (range)"
            CFG["adjust_schedule"] = mode == "Manual by year"
            if CFG["adjust_schedule"]:
                ed_df = schedule_editor(["Wells"], ["manual_schedule"], f"sched_{FT}")
                ui.chips([f"Total wells: {int(ed_df['Wells'].sum())}"])
            else:
                a, b = st.columns(2)
                rng("Number of producers", "num_producers", 1, 100, 1, box=a)
                rng("Drilling duration per well (days)", "drilling_duration", 0, 200, 1, box=b)
        a, b = st.columns(2)
        num("Well degradation factor", "degradation_factor", 0.1, 1.0, 0.001, box=a,
            help="Each next well's initial rate = previous × factor (when not diversified).")
        num(f"Economic limit per well ({UNIT_RATE}, 0 = off)", "economic_limit", 0.0, 5.0, 0.01, box=b)
    with c2.container(border=True):
        if RES_LEVEL:
            ui.section("🏔️", "Reservoir-level profile", "Ramp-up → plateau → decline, sampled per scenario")
            chk("Multiple reservoirs (e.g. Nahr Umr + Main Pay)", "res_multi",
                help="Describe each reservoir in its own row; run them together through one facility or one at a time.")
        if RES_LEVEL and CFG["res_multi"]:
            st.caption("Reservoir inputs are in the 🏔️ Reservoirs table below. In-place volumes there replace the "
                       "STOIIP / OGIIP range above.")
            rng("Incremental factor", "incremental_factor", 0.0, 1.0, 0.01)
        elif RES_LEVEL:
            if IS_GAS:
                rng("Plateau gas rate (MMscf/d)", "res_plateau_gas", 1.0, 2000.0, 1.0)
                rng("Gas recovery factor (EUR / OGIIP)", "res_rf_gas", 0.05, 0.95, 0.01)
            else:
                rng("Plateau oil rate (Mstb/d)", "res_plateau_oil", 1.0, 1000.0, 1.0)
                rng("Recovery factor (EUR / STOIIP)", "res_rf_oil", 0.02, 0.80, 0.01)
            rng("Ramp-up time (years)", "res_ramp", 0.0, 10.0, 0.1)
            rng("Plateau ends at fraction of EUR produced", "res_plfrac", 0.05, 0.90, 0.01)
            rng("Decline exponent b after plateau", "res_b", 0.0, 0.95, 0.01)
            rng("Incremental factor", "incremental_factor", 0.0, 1.0, 0.01)
            # live preview of the low / mid / high profiles
            tt = np.linspace(0, max((E._to_date(CFG["project_end_date"]) - E._to_date(CFG["project_start_date"])).days / 365.25, 1), 241)
            dtd = (tt[1] - tt[0]) * 365.25
            inpl = CFG["ogiip_range" if IS_GAS else "stoiip_range"]
            pl = CFG["res_plateau_gas" if IS_GAS else "res_plateau_oil"]
            rf_ = CFG["res_rf_gas" if IS_GAS else "res_rf_oil"]
            prev = {}
            for lab, f in (("Low", 0.0), ("Mid", 0.5), ("High", 1.0)):
                mix = lambda r: r[0] + f * (r[1] - r[0])
                q_, _ = E.plateau_profile(tt, dtd, min(mix(pl), CFG["maximum_rate"]) * CFG["production_uptime"],
                                          mix(CFG["res_ramp"]), mix(CFG["res_plfrac"]), mix(rf_) * mix(inpl) * 1000.0, mix(CFG["res_b"]))
                prev[lab] = q_
            figp = C.lines(tt, start_date, prev, "Profile preview (low / mid / high inputs)", UNIT_RATE, height=230,
                           colors={"Low": C.P90C, "Mid": C.P50C, "High": C.P10C})
            figp.update_layout(margin=dict(t=40))
            st.plotly_chart(figp, width="stretch", config=PLOT_CFG, key="pc_res")
        else:
            ui.section("📉", "Decline (Arps)", "Per-well type curve uncertainty")
            if IS_GAS:
                rng("Initial gas rate (MMscf/d)", "initial_rate_gas", 0.1, 200.0, 0.1)
            else:
                rng("Initial oil rate (Mstb/d)", "initial_rate_oil", 0.01, 20.0, 0.01)
            rng("Yearly decline (%)", "yearly_decline", 0, 200, 1)
            rng("Arps b", "arps_b", 0.0, 1.0, 0.01)
            rng("Incremental factor", "incremental_factor", 0.0, 1.0, 0.01)
            # live mini type-curve preview
            tt = np.linspace(0, 10, 121)
            qi = np.mean(CFG["initial_rate_gas" if IS_GAS else "initial_rate_oil"])
            prev = {f"b={b:.2f}, D={d:.0f}%": E.arps_decline(tt, qi, d / 100, b)
                    for d in CFG["yearly_decline"] for b in CFG["arps_b"]}
            figp = C.lines(tt, start_date, prev, "Type-curve envelope", UNIT_RATE, height=230)
            figp.update_layout(showlegend=False, margin=dict(t=40))
            st.plotly_chart(figp, width="stretch", config=PLOT_CFG, key="pc_tc")

    if RES_LEVEL and CFG["res_multi"]:
        with st.container(border=True):
            ui.section("🏔️", "Reservoirs", "One row per reservoir · ranges are sampled per scenario · all share the facility limit")
            u_in = "Bcf" if IS_GAS else "MMSTB"
            u_q = UNIT_RATE
            if "wd_res_table" not in ss or ss.get("res_table_base") is None:
                rdf = pd.DataFrame(CFG.get("res_table") or DEFAULTS["res_table"])
                for c_ in E.RES_COLS:
                    if c_ not in rdf.columns:
                        rdf[c_] = DEFAULTS["res_table"][0][c_]
                ss.res_table_base = rdf[E.RES_COLS]   # stable editor input: edits live in the widget state
            rdf = ss.res_table_base
            ncfg = lambda lab, lo=0.0, hi=None, st_=None, fmt="%.2f": st.column_config.NumberColumn(lab, min_value=lo, max_value=hi, step=st_, format=fmt)
            ed = st.data_editor(rdf, num_rows="dynamic", hide_index=True, width="stretch", key="wd_res_table",
                                column_config={
                                    "name": st.column_config.TextColumn("Reservoir", required=True),
                                    "active": st.column_config.CheckboxColumn("Active", default=True),
                                    "inplace_min": ncfg(f"In-place min ({u_in})", fmt="%.0f"), "inplace_max": ncfg(f"In-place max ({u_in})", fmt="%.0f"),
                                    "plateau_min": ncfg(f"Plateau min ({u_q})", fmt="%.1f"), "plateau_max": ncfg(f"Plateau max ({u_q})", fmt="%.1f"),
                                    "rf_min": ncfg("RF min", 0.0, 0.95, 0.01), "rf_max": ncfg("RF max", 0.0, 0.95, 0.01),
                                    "ramp": ncfg("Ramp-up (yr)", 0.0, 20.0, 0.1, "%.1f"), "plfrac": ncfg("Plateau ends (× EUR)", 0.0, 0.95, 0.01),
                                    "b": ncfg("Decline b", 0.0, 0.95, 0.01), "start": ncfg("Start (yr)", 0.0, 50.0, 0.25, "%.2f")})
            ed = ed.dropna(subset=["name"])
            for c_ in E.RES_COLS[2:]:
                ed[c_] = pd.to_numeric(ed[c_], errors="coerce").fillna(DEFAULTS["res_table"][0][c_])
            ed["active"] = ed["active"].fillna(True).astype(bool)
            CFG["res_table"] = json.loads(ed.to_json(orient="records"))
            act = [r["name"] for r in CFG["res_table"] if r.get("active") and str(r.get("name", "")).strip()]
            opts = ["All active together"] + [f"Only {n}" for n in act]
            r1, r2 = st.columns([1.4, 2])
            with r1:
                choice("Run", "res_run", opts, horizontal=False,
                       help="Together: all active reservoirs share the facility (production cap applies to the sum). "
                            "Only …: run one reservoir on its own (standalone).")
                bad = [r["name"] for r in CFG["res_table"] if r["inplace_min"] > r["inplace_max"] or r["plateau_min"] > r["plateau_max"]
                       or r["rf_min"] > r["rf_max"]]
                if bad:
                    st.error(f"min > max in: {', '.join(bad)}")
                if not act:
                    st.error("Tick at least one reservoir as Active.")
            with r2:
                rows_ = E.selected_reservoirs(CFG)
                if rows_:
                    tt = np.linspace(0, max((E._to_date(CFG["project_end_date"]) - E._to_date(CFG["project_start_date"])).days / 365.25, 1), 241)
                    dtd = (tt[1] - tt[0]) * 365.25
                    rl = [dict(q_pl=0.5 * (r["plateau_min"] + r["plateau_max"]) * CFG["production_uptime"],
                               eur=0.25 * (r["rf_min"] + r["rf_max"]) * (r["inplace_min"] + r["inplace_max"]) * 1000.0,
                               ramp=r["ramp"], plfrac=r["plfrac"], b=r["b"], start=r["start"]) for r in rows_]
                    qr, _ = E.plateau_multi(tt, dtd, rl, CFG["maximum_rate"] * CFG["production_uptime"])
                    xx = C.xvals(tt, start_date)
                    figr = C.stacked_area(xx, {r["name"]: qr[k] for k, r in enumerate(rows_)}, "Mid-case preview by reservoir", u_q,
                                          C.xtitle(), height=260,
                                          line=("Facility limit", np.full(len(tt), CFG["maximum_rate"] * CFG["production_uptime"]), C.MUTED))
                    st.plotly_chart(figr, width="stretch", config=PLOT_CFG, key="pc_res_multi")

    if IS_WI:
        c1, c2 = st.columns([1, 1.5], gap="medium")
        with c1.container(border=True):
            ui.section("💧", "Water injection", "Injector rates, life and aquifer")
            rng("Water injection rate per well (Mstb/d)", "water_injection_rate", 0.1, 20.0, 0.1)
            rng("Water injector life (years)", "water_injection_well_life", 1, 50, 1)
            num("Water injection efficiency", "water_injection_efficiency", 0.0, 1.0, 0.01,
                help="Pattern model: fraction of injected water that is effective (thief zones, out-of-zone).")
            rng("Aquifer strength", "aquifer_strength_range", 0.0, 1.0, 0.01)
            rng("Value of water (legacy model)", "value_of_water", 0.0, 1.0, 0.01)
            if IS_GI:
                st.markdown("---")
                ui.section("🔥", "Gas injection", "Legacy uplift model")
                rng("Gas injection rate per well (MMscf/d)", "gas_injection_rate", 0.1, 200.0, 0.1)
                rng("Gas injector life (years)", "gas_injection_well_life", 1, 50, 1)
                num("Gas injection efficiency", "gas_injection_efficiency", 0.0, 1.0, 0.01)
                rng("Value of gas", "value_of_gas", 0.0, 1.0, 0.01)
        with c2.container(border=True):
            ui.section("🧭", "Waterflood strategy", "Scheme, control and displacement physics")
            if RES_LEVEL:
                ui.insight("🏔️ Reservoir level is on: the oil profile comes from the plateau model, so pattern sweep physics is "
                           "not used. Injectors still follow the schedule, rates and lives above; VRR control can cap them "
                           "to replace a target share of the voidage.", C.ACCENT)
                choice("Injection control", "wi_control", ["Fixed rate per injector", "VRR target (voidage replacement)"],
                       horizontal=False)
                if CFG["wi_control"].startswith("VRR"):
                    num("VRR target", "vrr_target", 0.5, 1.5, 0.01)
            else:
                choice("Injection model", "wi_model", ["Pattern-based (physics-informed)", "Legacy (simple uplift)"])
            if str(CFG["wi_model"]).startswith("Pattern") and not RES_LEVEL:
                s1, s2 = st.columns([1.1, 1])
                with s1:
                    scheme = choice("Injection scheme", "wi_scheme", E.WI_SCHEME_NAMES, radio=False)
                    pre = E.WI_SCHEMES[scheme]
                    st.caption(pre["note"])
                    ui.chips([f"P:I {pre['pi_ratio']:.0f}:1", f"E_A×{pre['ea_factor']:.2f}", f"lag {pre['lag']} yr",
                              f"reach {pre['coverage']:.0%}"])
                    choice("Injection control", "wi_control", ["Fixed rate per injector", "VRR target (voidage replacement)"],
                           horizontal=False)
                    if CFG["wi_control"].startswith("VRR"):
                        num("VRR target", "vrr_target", 0.5, 1.5, 0.01)
                with s2:
                    st.plotly_chart(C.scheme_sketch(scheme, height=250), width="stretch", config={"staticPlot": True},
                                    key="pc_sketch")
                custom = scheme == "Custom" or chk("Fine-tune scheme parameters", "wi_custom")
                if custom:
                    ov = dict(CFG.get("wi_overrides") or {})
                    g = lambda k: float(ov.get(k, pre[k]))
                    o1, o2 = st.columns(2)
                    labels = [("pi_ratio", "Producers per injector", 0.5, 6.0, 0.1), ("ea_factor", "Areal sweep factor vs 5-spot", 0.5, 1.4, 0.01),
                              ("lag", "Response lag (yr)", 0.0, 5.0, 0.05), ("tau", "Response build-up (yr)", 0.0, 5.0, 0.05),
                              ("aquifer_loss", "Loss to aquifer (× aquifer)", 0.0, 0.9, 0.01), ("aquifer_overlap", "Overlap with aquifer drive", 0.0, 1.0, 0.01),
                              ("coverage", "STOIIP reachable", 0.1, 1.0, 0.01)]
                    for k_i, (k, lab, lo, hi, stp) in enumerate(labels):
                        box = o1 if k_i % 2 == 0 else o2
                        ov[k] = box.slider(lab, lo, hi, min(max(g(k), lo), hi), stp, key=f"ws_ov_{scheme}_{k}")
                    CFG["wi_overrides"] = ov
                if cur("couple_pvt"):
                    st.caption("🧪 PVT + RelPerm coupling is on: Bo, Bw, Swi, Sorw, viscosities and kr end-points below are "
                               "replaced by the 🧪 PVT and 📈 Rel Perm tabs.")
                with st.expander("Reservoir & fluid properties", expanded=False):
                    f1, f2 = st.columns(2)
                    num("Bo (rb/stb)", "wf_bo", 1.0, 3.0, 0.01, box=f1)
                    num("Bw (rb/stb)", "wf_bw", 0.95, 1.10, 0.01, box=f2)
                    num("Swi", "wf_swi", 0.05, 0.6, 0.01, box=f1)
                    num("Sorw", "wf_sorw", 0.05, 0.5, 0.01, box=f2)
                    rng("Oil viscosity (cp)", "wf_muo_range", 0.1, 200.0, 0.1, box=f1)
                    num("Water viscosity (cp)", "wf_muw", 0.2, 1.5, 0.01, box=f2)
                    num("krw end-point", "wf_krw", 0.05, 1.0, 0.01, box=f1)
                    num("kro end-point", "wf_kro", 0.1, 1.0, 0.01, box=f2)
                    rng("Vertical sweep Ev", "wf_ev_range", 0.1, 1.0, 0.01)
                if 1 - CFG["wf_swi"] - CFG["wf_sorw"] <= 0:
                    st.error("Swi + Sorw must be below 1.")
                M = E.mobility_ratio(np.mean(CFG["wf_muo_range"]), CFG["wf_muw"], CFG["wf_krw"], CFG["wf_kro"])
                m1, m2, m3 = st.columns(3)
                m1.metric("Mobility ratio M", f"{M:.2f}", "favourable" if M <= 1 else "unfavourable",
                          delta_color="normal" if M <= 1 else "inverse")
                m2.metric("E_A at breakthrough", f"{E.areal_sweep_bt(E.WI_SCHEMES[scheme]['ea_factor'], M):.2f}")
                m3.metric("Displacement E_D", f"{(1 - CFG['wf_swi'] - CFG['wf_sorw']) / (1 - CFG['wf_swi']):.2f}")
                with st.expander("All schemes at a glance"):
                    gcols = st.columns(3)
                    for k_i, nm in enumerate(E.WI_SCHEME_NAMES[:-1]):
                        gcols[k_i % 3].plotly_chart(C.scheme_sketch(nm, E.WI_SCHEME_SHORT[nm], height=200),
                                                    width="stretch", config={"staticPlot": True}, key=f"pc_g_{k_i}")
            elif not RES_LEVEL:
                st.info("Legacy model: uplift = aquifer strength × injection × efficiency × value of water (v3 behaviour).")

    c1, c2 = st.columns([1, 1.5], gap="medium")
    with c1.container(border=True):
        ui.section("🧩", "Modules", "Turn analyses on or off – they update live")
        chk("Economics", "calculate_economics")
        chk("Tornado (OAT proxy)", "calculate_tornado")
        if IS_GAS:
            chk("CGR from type curve", "calculate_cgr")
            chk("WGR from type curve", "calculate_wgr")
            if CFG["calculate_cgr"] or CFG["calculate_wgr"]:
                f = st.file_uploader("Gas type curve CSV", type=["csv"], key="wx_gas_tc",
                                     help="Columns: 'Normalized Cumulative Gas (Bcf)', 'CGR (bbl/MMscf)', 'WGR (bbl/MMscf)'")
                if f is not None:
                    ss.gas_tc = pd.read_csv(f)
        else:
            chk("Water cut from type curve", "calculate_water_cut")
            chk("GOR from type curve", "calculate_gor")
            if CFG["calculate_water_cut"] or CFG["calculate_gor"]:
                f = st.file_uploader("Oil type curve CSV", type=["csv"], key="wx_oil_tc",
                                     help="Columns: 'Normalized Cum Oil, MMstb', 'Water Cut, fr', 'GOR, scf/stb'")
                if f is not None:
                    ss.oil_tc = pd.read_csv(f)
        chk("CSV export", "export_csvs")
        st.markdown("---")
        chk("🧪 Use PVT & RelPerm in the prediction", "couple_pvt",
            help="On: water cut from Buckley-Leverett (layered), pressure and GOR from material balance with the PVT "
                 "correlations, waterflood mobility from the relperm end-points. Needs a re-run.")
        if CFG["couple_pvt"]:
            if IS_GAS:
                st.caption("Gas: pressure from p/Z with the chosen Z-factor correlation.")
                rng("Aquifer support (share of voidage)", "cp_aq_range", 0.0, 0.9, 0.01)
            else:
                rng("Water-contacted share of STOIIP", "cp_evol_range", 0.05, 1.0, 0.01,
                    help="Part of the oil in place that the water (aquifer or injection) sweeps through. Water cut follows the "
                         "layered Buckley-Leverett curve of the recovery inside this volume.")
                if not IS_WI:
                    rng("Aquifer support (share of voidage)", "cp_aq_range", 0.0, 0.9, 0.01)
                num("Gas-cap ratio m", "cp_gascap_m", 0.0, 3.0, 0.01)
                num("Max water handling (Mstb/d)", "cp_max_water", 5.0, 2000.0, 1.0,
                    help="Facility limit on produced water used by the coupled water forecast.")
            if not IS_GAS and (CFG["calculate_water_cut"] or CFG["calculate_gor"]):
                st.caption("Physics replaces the type-curve CSV for water cut and GOR while coupling is on.")
    with c2.container(border=True):
        ui.section("💰", "Economics", "Applied live to the simulated scenarios")
        if CFG["calculate_economics"]:
            e1, e2, e3 = st.columns(3)
            fnum("Gas price (USD/Mscf)" if IS_GAS else "Oil price (USD/bbl)", "econ_price_gas" if IS_GAS else "econ_price_oil", box=e1)
            fnum("OPEX (USD/Mscf)" if IS_GAS else "OPEX (USD/bbl)", "econ_opex_gas" if IS_GAS else "econ_opex_oil", box=e2)
            fnum("Discount rate (%)", "econ_discount", box=e3)
            fnum("Up-front CAPEX (MM$)", "econ_capex", box=e1)
            fnum("Producer well cost (MM$)", "econ_drill", box=e2)
            fnum("Royalty / tax (% revenue)", "econ_royalty", box=e3, minv=0.0, maxv=90.0)
            if IS_WI:
                fnum("Injector well cost (MM$)", "econ_inj_cost", box=e1)
                fnum("Water injection (USD/bbl)", "econ_wi_cost", box=e2)
                fnum("Produced water handling (USD/bbl)", "econ_water_handling", box=e3)
        else:
            st.caption("Economics is switched off in Modules.")

# =============================================================================
# RUN
# =============================================================================
if run_clicked:
    problems = []
    if E._to_date(CFG["project_end_date"]) <= E._to_date(CFG["project_start_date"]):
        problems.append("End date must be after start date.")
    if IS_WI:
        if sum(w for _, w in CFG["manual_producer_schedule"]) <= 0:
            problems.append("The schedule needs at least one producer.")
        if sum(w for _, w in CFG["manual_injector_schedule"]) <= 0:
            problems.append("The schedule needs at least one water injector.")
        if IS_GI and sum(w for _, w in CFG["manual_gas_injector_schedule"]) <= 0:
            problems.append("The schedule needs at least one gas injector.")
    elif CFG["adjust_schedule"] and sum(w for _, w in CFG["manual_schedule"]) <= 0:
        problems.append("The schedule needs at least one well.")
    if IS_WI and str(CFG["wi_model"]).startswith("Pattern") and 1 - CFG["wf_swi"] - CFG["wf_sorw"] <= 0:
        problems.append("Swi + Sorw must be below 1.")
    if problems:
        for p in problems:
            st.error(p)
    else:
        bar = st.progress(0.0, text="Running Monte Carlo…")
        res = E.run_monte_carlo(sim_cfg(CFG), progress=lambda f: bar.progress(f, text=f"Running Monte Carlo… {f:.0%}"))
        bar.empty()
        ss.results, ss.results_hash, ss.cmp = res, cfg_hash(CFG), None
        st.toast(f"Done: {len(res['runs']):,} runs in {res['runtime_s']:.1f}s", icon="✅")
        st.rerun()

# =============================================================================
# RESULTS
# =============================================================================
if RES is not None and RES["cfg"]["field_type"] != FT:
    RES = None
RC = RES["cfg"] if RES is not None else None


def need_results(tab):
    with tab:
        ui.empty_state("🛰️", "No results yet", "Set your inputs in <b>⚙️ Setup</b> and press <b>▶ Run simulation</b> in the sidebar.")


def plot(fig, key):
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=key)


def fmt(v, d=1):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:,.{d}f}"


if RES is None:
    for name in NEEDS_RESULTS:
        need_results(TABS[name])
else:
    t = RES["t"]
    dt = RES["dt_days"]
    N = len(RES["runs"])
    sd0 = E._to_date(RC["project_start_date"])
    start_dt = datetime(sd0.year, sd0.month, sd0.day)
    prod, cum, incr = RES["prod"], RES["cum"], RES["incr"]
    p90c, p50c, p10c = E.pct(cum[:, -1])
    p90i, p50i, p10i = RES["final_incr_p"]
    pk90, pk50, pk10 = E.pct(RES["peak"])
    P50_IDX = RES["p_index"]["P50"]
    rf_end = RES["rf"][:, -1]
    ECON = None
    if CFG["calculate_economics"]:
        ekey = json.dumps(econ_inputs(CFG), sort_keys=True)
        if ss.get("econ_key") != (id(RES), ekey):
            ss.econ = E.economics_all(RES, econ_inputs(CFG))
            ss.econ_key = (id(RES), ekey)
        ECON = ss.econ
    pattern = E.is_pattern_model(RC)

    # ------------------------------------------------------------------ OVERVIEW
    with TABS["📊 Overview"]:
        k = st.columns(6)
        ui.kpi(k[0], f"{PROD_NAME} cumulative · P50", fmt(p50c), UNIT_VOL, f"P90 <b>{fmt(p90c)}</b> · P10 <b>{fmt(p10c)}</b>", PCOL)
        ui.kpi(k[1], "Incremental · P50", fmt(p50i), UNIT_VOL, f"P90 <b>{fmt(p90i)}</b> · P10 <b>{fmt(p10i)}</b>", C.ACCENT)
        pk_t = np.median(RES["peak_time"])
        ui.kpi(k[2], "Peak rate · P50", fmt(pk50), UNIT_RATE, f"around <b>{(start_dt + timedelta(days=pk_t * 365.25)):%b %Y}</b>", C.P10C)
        ui.kpi(k[3], "Recovery factor · P50", f"{np.median(rf_end) * 100:.1f}", "%", f"P90 <b>{np.percentile(rf_end, 10) * 100:.1f}%</b> · P10 <b>{np.percentile(rf_end, 90) * 100:.1f}%</b>", C.WATER)
        nprod = np.median([sum(1 for w in r["schedule"] if E._kind(w["well"]) == "P") for r in RES["runs"]])
        ninj = np.median([sum(1 for w in r["schedule"] if E._kind(w["well"]) != "P") for r in RES["runs"]])
        ui.kpi(k[4], "Wells · P50", f"{nprod:.0f}", "prod.", (f"+ <b>{ninj:.0f}</b> injectors" if IS_WI else f"max slots <b>{RC['max_slots']}</b>"), C.GINJ)
        if ECON is not None:
            npv = ECON["npv"]
            ui.kpi(k[5], f"NPV{CFG['econ_discount']:.0f} · P50", fmt(np.median(npv), 0), "MM$",
                   f"P(NPV>0) <b>{np.mean(npv > 0):.0%}</b>", C.CASH)
        else:
            ui.kpi(k[5], "Runtime", f"{RES['runtime_s']:.1f}", "s", f"<b>{N:,}</b> scenarios", C.MUTED)
        st.write("")
        a, b = st.columns([2, 1], gap="medium")
        with a.container(border=True):
            show_tr = False if C.PROFILE_CLASSIC else st.toggle("Show individual scenarios", value=False, key="wx_ov_traces")
            plot(C.fan(t, prod, start_dt, PCOL, f"Total {PROD_NAME} Production Profile", UNIT_RATE, n_traces=80 if show_tr else 0,
                       subtitle=None if C.PROFILE_CLASSIC else "Shaded band = P90–P10 range across all runs", annotate_peak=True,
                       height=470, quantity=f"{PROD_NAME} Rate"), "ov_rate")
        with b.container(border=True):
            plot(C.exceedance(incr[:, -1], PCOL, "Incremental outcome", UNIT_VOL, height=440), "ov_exc")
        a, b = st.columns([2, 1], gap="medium")
        with a.container(border=True):
            _rec = float(np.mean(RES["recoverable"]))
            hl = (_rec, "mean recoverable volume", C.MUTED) if RC.get("enforce_volume_cap", True) and _rec < 2.5 * float(cum[:, -1].max()) else None
            plot(C.fan(t, cum, start_dt, PCOL, f"Cumulative {PROD_NAME} Production", UNIT_VOL, annotate_end=True, hline=hl, height=400,
                       quantity=f"Cumulative {PROD_NAME}"), "ov_cum")
        with b.container(border=True):
            ui.section("✨", "Insights", "Generated from this run")
            spread = p10c / p90c if p90c > 0 else np.nan
            ui.insight(f"P50 cumulative <b>{p50c:,.1f} {UNIT_VOL}</b>. P10/P90 ratio <b>{spread:.1f}×</b> – "
                       + ("wide uncertainty; the decline and rate ranges dominate." if spread > 2.5 else "moderate uncertainty."), PCOL)
            capped = np.median(RES["rate_capped_frac"])
            if capped > 0.15:
                ui.insight(f"The facility limit ({RC['maximum_rate']:g} {UNIT_RATE}) is binding <b>{capped:.0%}</b> of the time in the P50 run: "
                           "a debottleneck could accelerate production.", C.GINJ)
            if RES["volume_capped_share"] > 0:
                ui.insight(f"<b>{RES['volume_capped_share']:.0%}</b> of runs hit the recoverable-volume cap: well count or rates are high for the in-place volume.", C.P90C)
            elif np.median(rf_end) < 0.05:
                ui.insight(f"Recovery factor at end is only <b>{np.median(rf_end):.1%}</b> of {'OGIIP' if IS_GAS else 'STOIIP'}: the volume is far from limiting.", C.WATER)
            if IS_WI and pattern:
                bt = [r["extras"]["breakthrough_time"] for r in RES["runs"] if r["extras"]["breakthrough_time"] is not None]
                comp = np.median([r["extras"]["completeness"] for r in RES["runs"]])
                ui.insight(f"💧 {RC['wi_scheme']}: water breakthrough in <b>{len(bt) / N:.0%}</b> of runs"
                           + (f" (P50 after {np.median(bt):.1f} yr)" if bt else "") + f"; pattern completeness <b>{comp:.0%}</b>.", C.WATER)
                if comp < 0.8:
                    ui.insight("Too few injectors for this scheme – part of the reservoir is not under flood. See 💧 Injection → scheme comparison.", C.P90C)
            if ECON is not None:
                cP50 = ECON["cases"]["P50"]
                ui.insight(f"💰 P50 case NPV <b>{cP50['npv']:,.0f} MM$</b>, IRR <b>{fmt((cP50['irr'] or np.nan) * 100)}%</b>, "
                           f"discounted payback <b>{fmt(cP50['dpp'])}</b> yr.", C.CASH)

    # ------------------------------------------------------------------ PRODUCTION
    with TABS["🛢️ Production"]:
        tr = False if C.PROFILE_CLASSIC else st.toggle("Show individual scenarios", value=False, key="wx_pr_traces")
        if RES.get("res_prod"):
            with st.container(border=True):
                rp_ = RES["res_prod"]
                ui.section("🏔️", "By reservoir", f"{len(rp_)} reservoir(s) · " + str(RC.get("res_run", "All active together")))
                k = st.columns(max(len(rp_), 1) + 1)
                for k_i, (nm, arr) in enumerate(rp_.items()):
                    cr = np.sum(arr, axis=1) * dt / 1000.0
                    ui.kpi(k[k_i], f"{nm} · P50", fmt(np.median(cr)), UNIT_VOL, f"P90 <b>{fmt(np.percentile(cr, 10))}</b> · P10 <b>{fmt(np.percentile(cr, 90))}</b>",
                           C.SERIES[k_i % len(C.SERIES)], small=True)
                ui.kpi(k[-1], "Total · P50", fmt(p50c), UNIT_VOL, f"P90 <b>{fmt(p90c)}</b> · P10 <b>{fmt(p10c)}</b>", PCOL, small=True)
                a, b = st.columns(2, gap="medium")
                with a:
                    plot(C.stacked_area(C.xvals(t, start_dt), {nm: np.median(arr, axis=0) for nm, arr in rp_.items()},
                                        "P50 rate by reservoir (stacked)", UNIT_RATE, C.xtitle(),
                                        line=("Facility limit", np.full(len(t), RC["maximum_rate"] * RC["production_uptime"]), C.MUTED)), "pr_res_stack")
                with b:
                    pick = st.selectbox("Reservoir", list(rp_), key="wx_res_pick", label_visibility="collapsed")
                    plot(C.fan(t, rp_[pick], start_dt, PCOL, f"{pick} – {PROD_NAME} Production Profile", UNIT_RATE, annotate_peak=True,
                               quantity=f"{PROD_NAME} Rate", height=380), "pr_res_fan")
        ntr = 120 if tr else 0
        a, b = st.columns(2, gap="medium")
        with a.container(border=True):
            plot(C.fan(t, prod, start_dt, PCOL, f"Total {PROD_NAME} Production Profile", UNIT_RATE, n_traces=ntr, annotate_peak=True,
                       quantity=f"{PROD_NAME} Rate"), "pr_rate")
        with b.container(border=True):
            plot(C.fan(t, incr, start_dt, PCOL, "Incremental Production", UNIT_VOL, n_traces=ntr, annotate_end=True,
                       quantity="Incremental"), "pr_incr")
        a, b = st.columns(2, gap="medium")
        with a.container(border=True):
            plot(C.fan(t, cum, start_dt, PCOL, f"Cumulative {PROD_NAME} Production", UNIT_VOL, n_traces=ntr, annotate_end=True,
                       hline=hl, quantity=f"Cumulative {PROD_NAME}"), "pr_cum")
        with b.container(border=True):
            ext = float(np.mean(RES["recoverable"]))
            mx = float(cum[:, -1].max())
            plot(C.fan(t, RES["rf"] * 100, start_dt, C.WATER, "Recovery Factor", "% of in-place", n_traces=ntr, annotate_end=True,
                       quantity="RF"), "pr_rf")
            if mx > ext:
                st.warning(f"Max cumulative ({mx:,.1f}) exceeds the mean extractable volume ({ext:,.1f} {UNIT_VOL}).")
            elif cum[:, -1].min() < 0.1 * float(np.mean(RES["stoiip"])):
                st.caption(f"ℹ️ Lowest cumulative ({cum[:, -1].min():,.1f}) is below 10% of mean in-place – check for under-production.")
        a, b = st.columns(2, gap="medium")
        with a.container(border=True):
            _psub = ("Material balance with PVT (Havlena-Odeh, Tarner GOR)" if RC.get("couple_pvt") and not IS_GAS else
                     "p/Z material balance" if RC.get("couple_pvt") else
                     "With injection: net voidage = oil + produced water − injected water/gas − aquifer" if IS_WI else "Simple depletion: P = Pi·(1 − Np/N)")
            plot(C.fan(t, RES["pressure"], start_dt, "#94A3B8", "Reservoir Pressure", "psia", n_traces=ntr, subtitle=_psub,
                       quantity="Pressure"), "pr_p")
        with b.container(border=True):
            if IS_WI:
                plot(C.fan(t, RES["wi_total"], start_dt, C.WATER, "Water injection rate", "Mstb/d", n_traces=ntr), "pr_wi")
            else:
                plot(C.fan(t, RES["wells_total"], start_dt, C.GINJ, "Active wells", "wells", n_traces=ntr), "pr_aw")
        if IS_GI:
            with st.container(border=True):
                plot(C.fan(t, RES["gi_total"], start_dt, C.GINJ, "Gas injection rate", "MMscf/d", n_traces=ntr), "pr_gi")

        # annual
        P90p, P50p, P10p = E.pct(prod)
        P90i_t, P50i_t, P10i_t = E.pct(incr)
        P90c_t, P50c_t, P10c_t = E.pct(cum)
        ann = [E.annualize(x) for x in (P90p, P50p, P10p)]
        anni = [E.annualize(x) for x in (P90i_t, P50i_t, P10i_t)]
        annc = [E.annualize(x) for x in (P90c_t, P50c_t, P10c_t)]
        yrs = np.arange(1, len(ann[0]) + 1)
        with st.container(border=True):
            plot(C.annual_combo(yrs, ann, anni, UNIT_RATE, UNIT_VOL, "Annualised rates and incremental volume", PCOL), "pr_ann")
            ann_df = pd.DataFrame({"Year": yrs, "Calendar": sd0.year + yrs - 1})
            for lab, r_, c_, i_ in zip(("P90", "P50", "P10"), ann, annc, anni):
                ann_df[f"{lab} rate ({UNIT_RATE})"] = r_
            for lab, c_ in zip(("P90", "P50", "P10"), annc):
                ann_df[f"{lab} cumulative ({UNIT_VOL})"] = c_
            for lab, i_ in zip(("P90", "P50", "P10"), anni):
                ann_df[f"{lab} incremental ({UNIT_VOL})"] = i_
            ss.ann_df = ann_df
            ye = [E.year_end(x, t) for x in (P90p, P50p, P10p, P90c_t, P50c_t, P10c_t, P90i_t, P50i_t, P10i_t)]
            ye_df = pd.DataFrame({"Year": np.arange(1, len(ye[0]) + 1)})
            for name_, arr in zip([f"{p} year-end {q}" for q in (f"rate ({UNIT_RATE})", f"cumulative ({UNIT_VOL})", f"incremental ({UNIT_VOL})") for p in ("P90", "P50", "P10")], ye):
                ye_df[name_] = arr
            ss.ye_df = ye_df
            t1, t2 = st.tabs(["Annualised table", "Year-end table (last day of year)"])
            t1.dataframe(ann_df.style.format(precision=2), hide_index=True, width="stretch")
            t2.dataframe(ye_df.style.format(precision=2), hide_index=True, width="stretch")

    # ------------------------------------------------------------------ WELLS
    with TABS["🏗️ Wells"]:
        case = st.segmented_control("Representative scenario", ["P90", "P50", "P10"], default="P50", key="wx_case") or "P50"
        idx = RES["p_index"][case]
        run = RES["runs"][idx]
        sc = RES["scenarios"][idx]
        prods = [w for w in run["schedule"] if E._kind(w["well"]) == "P"]
        a, b = st.columns([1.4, 1], gap="medium")
        with a.container(border=True):
            plot(C.stacked_wells(t, start_dt, run["well_prod"], [w["well"] for w in prods],
                                 f"{case} scenario · well-by-well {PROD_NAME.lower()} rate (stacked)", UNIT_RATE), "we_stack")
        with b.container(border=True):
            ui.section("📋", f"{case} scenario", f"Run #{idx + 1} of {N:,}")
            cc = st.columns(2)
            ui.kpi(cc[0], "Final incremental", f"{incr[idx, -1]:,.1f}", UNIT_VOL, accent=C.ACCENT, small=True)
            ui.kpi(cc[1], "Peak rate", f"{RES['peak'][idx]:,.1f}", UNIT_RATE, accent=PCOL, small=True)
            ui.kpi(cc[0], "Producers", f"{len(prods)}", "", accent=C.OIL, small=True)
            ui.kpi(cc[1], "Injectors", f"{len(run['schedule']) - len(prods)}", "", accent=C.WATER, small=True)
            ui.kpi(cc[0], "In-place", f"{sc['stoiip']:,.0f}", "Bcf" if IS_GAS else "MMSTB", accent=C.P10C, small=True)
            ui.kpi(cc[1], "Incremental factor", f"{sc.get('incremental_factor', 1):.2f}", "", accent=C.GINJ, small=True)
            w0 = prods[0] if prods else {}
            if w0:
                ui.chips([f"qi {w0['rate']:.2f}", f"D {w0['di'] * 100:.1f}%/yr", f"b {w0['b']:.2f}"])
        with st.container(border=True):
            plot(C.gantt(run["schedule"], start_dt, f"{case} well schedule"), "we_gantt")
        with st.expander(f"{case} scenario – well details table"):
            rows = []
            for k_w, w in enumerate(run["schedule"]):
                kind = E._kind(w["well"])
                cumw = np.sum(run["well_prod"][k_w] * dt) / 1000 if kind == "P" and k_w < len(run["well_prod"]) else np.nan
                rows.append({"Well": w["well"], "Type": {"P": "Producer", "WI": "Water injector", "GI": "Gas injector"}[kind],
                             "Start": (start_dt + timedelta(days=w["start"] * 365.25)).date(),
                             "End": (start_dt + timedelta(days=w["end"] * 365.25)).date(),
                             "Rate": w.get("rate"), "Decline %": w.get("di", np.nan) * 100 if "di" in w else np.nan,
                             "b": w.get("b", np.nan), f"Cumulative ({UNIT_VOL})": cumw})
            st.dataframe(pd.DataFrame(rows).style.format(precision=2), hide_index=True, width="stretch")
        a, b = st.columns(2, gap="medium")
        with a.container(border=True):
            if IS_WI:
                plot(C.lines(t, start_dt, {"Total · P50": np.median(RES["wells_total"], axis=0),
                                           "Producers · P50": np.median(RES["wells_P"], axis=0),
                                           "Water injectors · P50": np.median(RES["wells_WI"], axis=0),
                                           **({"Gas injectors · P50": np.median(RES["wells_GI"], axis=0)} if IS_GI else {})},
                             f"Active wells (slot limit {RC['max_slots']})", "wells"), "we_act")
            else:
                plot(C.fan(t, RES["wells_total"], start_dt, C.GINJ, f"Active wells (slot limit {RC['max_slots']})", "wells"), "we_act")
        with b.container(border=True):
            init_rates = [w[np.argmax(w > 0)] for r in RES["runs"] for w in r["well_prod"] if np.any(w > 0)]
            plot(C.histogram(init_rates, PCOL, f"Initial {PROD_NAME.lower()} rate per well", UNIT_RATE), "we_ir")
        with st.container(border=True):
            eur = [np.sum(w * dt * s_.get("incremental_factor", 1.0)) / 1000 for s_, r in zip(RES["scenarios"], RES["runs"])
                   for w in r["well_prod"] if np.sum(w) > 0]
            plot(C.histogram(eur, C.ACCENT, "EUR per well (incremental)", UNIT_VOL), "we_eur")

    # ------------------------------------------------------------------ INJECTION
    if IS_WI:
        with TABS["💧 Injection & VRR"]:
            vi, vc, vw = RES["vrr_inst"], RES["vrr_cum"], RES["vrr_cum_water"]
            with st.container(border=True):
                ui.section("⚖️", "Voidage replacement ratio (VRR)",
                           "Reservoir barrels injected ÷ reservoir barrels produced. "
                           + ("Water + gas injection" if IS_GI else "Water injection") + " · "
                           + ("PVT-coupled Bo, Bw, Bg, Rs and free gas" if RC.get("couple_pvt") else "Bo, Bw from inputs, Bg from PVT"))
                k = st.columns(5)
                v_end = float(np.nanmedian(vc[:, -1]))
                ui.kpi(k[0], "Cumulative VRR · P50", f"{v_end:.2f}", "", f"P90 <b>{np.nanpercentile(vc[:, -1], 10):.2f}</b> · P10 <b>{np.nanpercentile(vc[:, -1], 90):.2f}</b>",
                       C.OIL if 0.9 <= v_end <= 1.1 else C.GINJ, small=True)
                act = np.nanmedian(np.where(np.isfinite(vi), vi, np.nan), axis=0)
                ui.kpi(k[1], "Instantaneous VRR · P50 avg", f"{np.nanmean(act):.2f}" if np.any(np.isfinite(act)) else "–", "", "over producing time", C.ACCENT, small=True)
                wsh = np.nansum(RES["inj_w_rb"]) / max(np.nansum(RES["inj_w_rb"] + RES["inj_g_rb"]), 1e-9)
                ui.kpi(k[2], "Water share of injection", f"{wsh:.0%}", "", "reservoir volume" + (f" · gas <b>{1 - wsh:.0%}</b>" if IS_GI else ""), C.WATER, small=True)
                cumv = np.median(np.sum(RES["voidage_rb"], axis=1) * dt / 1e3)
                ui.kpi(k[3], "Voidage · P50", fmt(cumv), "MMrb", "oil + water + free gas", C.P90C, small=True)
                ui.kpi(k[4], "Final pressure · P50", f"{np.median(RES['pressure'][:, -1]):,.0f}", "psia",
                       f"start <b>{np.median(RES['pressure'][:, 0]):,.0f}</b>", C.P10C, small=True)
                a, b = st.columns(2, gap="medium")
                with a:
                    plot(C.fan(t, np.nan_to_num(vc), start_dt, C.GINJ, "Cumulative VRR", "", hline=(1.0, "VRR = 1", C.MUTED),
                               quantity="Cumulative VRR", annotate_end=True), "in_vrr_cum")
                with b:
                    plot(C.fan(t, np.nan_to_num(np.clip(vi, 0, 5)), start_dt, C.WATER, "Instantaneous VRR", "",
                               hline=(1.0, "VRR = 1", C.MUTED), quantity="VRR"), "in_vrr_inst")
                i50 = RES["p_index"]["P50"]
                xx = C.xvals(t, start_dt)
                ser = {"Water injected": RES["inj_w_rb"][i50]}
                if IS_GI:
                    ser["Gas injected"] = RES["inj_g_rb"][i50]
                plot(C.stacked_area(xx, ser, "P50 scenario · injection vs voidage (reservoir volume)", "Mrb/d", C.xtitle(),
                                    colors={"Water injected": C.WATER, "Gas injected": C.GINJ},
                                    line=("Production voidage", RES["voidage_rb"][i50], C.P90C), height=360), "in_vrr_stack")
                if v_end < 0.8:
                    st.caption(f"⚠️ P50 cumulative VRR {v_end:.2f} < 0.8 – pressure keeps falling; add injectors or raise rates.")
                elif v_end > 1.3:
                    st.caption(f"⚠️ P50 cumulative VRR {v_end:.2f} > 1.3 – over-injection; check fracture pressure and cycling.")
            if RC.get("forecast_level", "Well level").startswith("Reservoir"):
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.fan(t, RES["wi_total"], start_dt, C.WATER, "Water Injection Rate", "Mstb/d", quantity="Water Injection"), "in_wi_res")
                with b.container(border=True):
                    if IS_GI:
                        plot(C.fan(t, RES["gi_total"], start_dt, C.GINJ, "Gas Injection Rate", "MMscf/d", quantity="Gas Injection"), "in_gi_res")
                    else:
                        plot(C.fan(t, RES["pressure"], start_dt, "#94A3B8", "Reservoir Pressure", "psia", quantity="Pressure"), "in_p_res")
            elif not pattern:
                ui.insight("Legacy injection model is active. Switch to <b>Pattern-based</b> in Setup → Waterflood strategy "
                           "for sweep, breakthrough, water cut, VRR diagnostics and the scheme comparison.", C.GINJ)
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.fan(t, RES["wi_total"], start_dt, C.WATER, "Water injection rate", "Mstb/d"), "in_wi_leg")
                with b.container(border=True):
                    plot(C.fan(t, RES["pressure"], start_dt, C.P10C, "Reservoir pressure", "psia"), "in_p_leg")
            else:
                bo, bw = RC["wf_bo"], RC["wf_bw"]
                wp, inj, wfo = RES["wp_total"], RES["wi_total"], RES["wf_oil"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    wc = np.where(prod + wp > 0, wp / (prod + wp), 0.0)
                    cv = np.cumsum(prod * bo + wp * bw, axis=1)
                    vrr = np.where(cv > 0, np.cumsum(inj * bw, axis=1) / cv, 0.0)
                ex = [r["extras"] for r in RES["runs"]]
                bt = np.array([e["breakthrough_time"] for e in ex if e["breakthrough_time"] is not None])
                inj_end = inj.sum(axis=1) * dt / 1000
                wf_end = wfo.sum(axis=1) * dt / 1000
                k = st.columns(6)
                ui.kpi(k[0], "Mobility ratio", f"{np.median([e['mobility_ratio'] for e in ex]):.2f}", "M",
                       "≤ 1 favourable", C.WATER)
                ui.kpi(k[1], "Sweep at breakthrough", f"{np.median([e['ea_bt'] for e in ex]):.2f}", "E_A", RC["wi_scheme"].split(" (")[0], C.ACCENT)
                comp = np.median([e["completeness"] for e in ex])
                ui.kpi(k[2], "Pattern completeness", f"{comp:.0%}", "", "injectors vs scheme need", C.OIL if comp >= 0.8 else C.P90C)
                ui.kpi(k[3], "Breakthrough · P50", f"{np.median(bt):.1f}" if len(bt) else "none", "yr" if len(bt) else "",
                       f"in <b>{len(bt) / N:.0%}</b> of runs", C.P10C)
                ui.kpi(k[4], "Waterflood oil · P50", fmt(np.median(wf_end)), "MMSTB", f"water in <b>{fmt(np.median(inj_end))}</b> MMbbl", C.OIL)
                ui.kpi(k[5], "Oil per bbl injected", f"{np.median(np.where(inj_end > 0, wf_end / np.maximum(inj_end, 1e-9), 0)):.2f}", "bbl/bbl", "P50", C.CASH)
                st.write("")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.fan(t, wfo, start_dt, C.OIL, "Injection-driven (incremental) oil", "Mstb/d"), "in_wfo")
                with b.container(border=True):
                    if wp.max() > 0:
                        plot(C.fan(t, wp, start_dt, C.WATER, "Produced water (injection-driven)", "Mstb/d"), "in_wp")
                    else:
                        ui.section("💧", "Produced water (injection-driven)")
                        ui.empty_state("🧊", "No water production", "No run reaches breakthrough inside the project window – "
                                       "injected volume stays below the breakthrough pore volume.")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.fan(t, wc * 100, start_dt, C.WATER, "Water cut", "%"), "in_wc")
                with b.container(border=True):
                    plot(C.fan(t, np.nan_to_num(vw), start_dt, C.WATER, "Cumulative VRR – water only", "",
                               hline=(1.0, "VRR = 1", C.MUTED), quantity="Water VRR"), "in_vrr")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    if len(bt):
                        plot(C.histogram(bt, C.WATER, "Water breakthrough time", "years from start"), "in_bt")
                    else:
                        ui.section("⏱️", "Water breakthrough time")
                        ui.empty_state("🧊", "No breakthrough", "Injected volume stays below the breakthrough pore volume in every run.")
                with b.container(border=True):
                    plot(C.fan(t, RES["pressure"], start_dt, C.P10C, "Reservoir pressure with injection", "psia"), "in_p")

                # ---------- scheme comparison
                st.markdown("### 🏁 Injection scheme shoot-out")
                st.caption("Every scheme runs on the same producers and the same random numbers – a fair, like-for-like comparison.")
                with st.container(border=True):
                    q1, q2, q3, q4 = st.columns([2.2, 1, 1.2, 1])
                    sel = q1.multiselect("Schemes", E.WI_SCHEME_NAMES, default=E.WI_SCHEME_NAMES[:-1], key="wx_cmp_sel",
                                         format_func=lambda x: E.WI_SCHEME_SHORT[x])
                    nsim = q2.number_input("Runs / scheme", 50, 2000, 200, 50, key="wx_cmp_n")
                    scale = q3.toggle("Size injectors to each scheme's P:I", value=True, key="wx_cmp_scale")
                    go_cmp = q4.button("Run comparison", type="primary", width="stretch")
                    ck = (id(RES), tuple(sel), int(nsim), bool(scale), json.dumps(econ_inputs(CFG), sort_keys=True) if ECON is not None else None)
                    if go_cmp and sel:
                        pb = st.progress(0.0, text="Comparing schemes…")
                        rows, prof = E.compare_schemes(RES, sel, int(nsim), scale, econ_inputs(CFG) if ECON is not None else None,
                                                       progress=lambda f: pb.progress(f, text=f"Comparing schemes… {f:.0%}"))
                        pb.empty()
                        ss.cmp = {"key": ck, "rows": rows, "prof": prof}
                    if ss.get("cmp") and ss.cmp["key"][0] == id(RES):
                        rows, prof = ss.cmp["rows"], ss.cmp["prof"]
                        if ss.cmp["key"] != ck:
                            st.caption("Settings changed since this comparison – press Run comparison to refresh.")
                        best = max(rows, key=lambda r: r["Cum P50"])
                        eff = max(rows, key=lambda r: r["WF oil / injector"])
                        k = st.columns(3)
                        ui.kpi(k[0], "Most oil · P50", best["Scheme"], "", f"<b>{best['Cum P50']:,.1f}</b> MMSTB · {best['Injectors']} injectors", C.OIL)
                        ui.kpi(k[1], "Best oil per injector", eff["Scheme"], "", f"<b>{eff['WF oil / injector']:,.2f}</b> MMSTB / injector", C.ACCENT)
                        if "NPV P50" in rows[0]:
                            nb = max(rows, key=lambda r: r["NPV P50"])
                            ui.kpi(k[2], "Highest NPV · P50", nb["Scheme"], "", f"<b>{nb['NPV P50']:,.0f}</b> MM$", C.CASH)
                        else:
                            ui.kpi(k[2], "Highest NPV", "–", "", "turn on Economics in Setup", C.MUTED)
                        st.write("")
                        a, b = st.columns([1.3, 1], gap="medium")
                        with a:
                            _ser = {E.WI_SCHEME_SHORT.get(n_, n_): v for n_, v in prof.items()}
                            plot(C.lines(t, start_dt, _ser, "P50 oil rate by scheme", "Mstb/d", height=460,
                                         colors={k_: C.scheme_color(k_) for k_ in _ser}), "cmp_lines")
                        with b:
                            plot(C.comparison_bars(rows, "MMSTB"), "cmp_bars")
                        a, b = st.columns(2, gap="medium")
                        with a:
                            plot(C.bubble_tradeoff(rows, "Injectors", "Cum P50", "Water inj P50", "Injectors (P50)",
                                                   "Cumulative oil P50 (MMSTB)", "Oil vs injector count (bubble = water injected)"), "cmp_bub")
                        with b:
                            if "NPV P50" in rows[0]:
                                plot(C.bubble_tradeoff(rows, "Cum P50", "NPV P50", "Injectors", "Cumulative oil P50 (MMSTB)",
                                                       "NPV P50 (MM$)", "Value vs volume (bubble = injectors)"), "cmp_npv")
                            else:
                                plot(C.bubble_tradeoff(rows, "BT P50 (yr)", "Oil/water", "Injectors", "Breakthrough P50 (yr)",
                                                       "Oil per bbl injected", "Efficiency vs breakthrough"), "cmp_eff")
                        df = pd.DataFrame(rows).drop(columns=["scheme_full"]).sort_values("Cum P50", ascending=False)
                        df.insert(0, "Rank", np.arange(1, len(df) + 1))
                        ss.cmp_df = df
                        st.dataframe(df.style.format(precision=2), hide_index=True, width="stretch")
                    else:
                        ui.empty_state("🏁", "Ready when you are", "Pick schemes and press <b>Run comparison</b>.")

    # ------------------------------------------------------------------ FLUIDS
    if fluids_on:
        with TABS["🌊 Fluids"]:
            norm = E.normalize_cum(cum)
            if RC.get("couple_pvt") and "gor" in RES:
                ui.insight("🧪 <b>Physics-based ensembles</b>: water cut from layered Buckley-Leverett (📈 Rel Perm), pressure and "
                           "GOR from material balance with the 🧪 PVT correlations – one curve per Monte Carlo run.", C.ACCENT)
                wcp, gorp, wrp, grp = RES["wc"], RES["gor"], RES["wp_total"], RES["gas_rate"]
                k = st.columns(4)
                ui.kpi(k[0], "Water cut at end · P50", f"{np.median(wcp[:, -1]) * 100:.0f}", "%",
                       f"P90 <b>{np.percentile(wcp[:, -1], 10) * 100:.0f}%</b> · P10 <b>{np.percentile(wcp[:, -1], 90) * 100:.0f}%</b>", C.WATER, small=True)
                ui.kpi(k[1], "GOR at end · P50", f"{np.median(gorp[:, -1]):,.0f}", "scf/stb", f"Rsi <b>{RC.get('pvt_rsi', 0):,.0f}</b>", C.GAS, small=True)
                ui.kpi(k[2], "Cumulative water · P50", fmt(np.median(np.sum(wrp, axis=1) * dt / 1000)), "MMbbl", "", C.WATER, small=True)
                ui.kpi(k[3], "Cumulative gas · P50", fmt(np.median(np.sum(grp, axis=1) * dt / 1000)), "Bcf", "", C.GAS, small=True)
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.fan(t, wcp * 100, start_dt, C.WATER, "Water Cut", "%", quantity="Water Cut"), "fl_cwc")
                with b.container(border=True):
                    plot(C.fan(t, wrp, start_dt, C.WATER, "Water Production Profile", "Mstb/d", annotate_peak=True, quantity="Water Rate"), "fl_cwr")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.fan(t, gorp, start_dt, C.GAS, "Producing GOR", "scf/stb", quantity="GOR"), "fl_cgor")
                with b.container(border=True):
                    plot(C.fan(t, grp, start_dt, C.GAS, "Gas Production Profile", "MMscf/d", annotate_peak=True, quantity="Gas Rate"), "fl_cgr")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.fan(t, RES["pressure"], start_dt, "#94A3B8", "Reservoir Pressure (material balance)", "psia", quantity="Pressure",
                               hline=(RES["pb"], f"Pb {RES['pb']:,.0f} psia", C.GAS) if RES.get("pb") else None), "fl_cp")
                with b.container(border=True):
                    plot(C.fan(t, RES["sg"] * 100, start_dt, C.GINJ, "Free gas saturation in the oil zone", "%", quantity="Sg"), "fl_csg")
                ao = [E.annualize(np.percentile(prod, q, axis=0)) for q in (10, 50, 90)]
                aw = [E.annualize(np.percentile(wrp, q, axis=0)) for q in (10, 50, 90)]
                ag = [E.annualize(np.percentile(grp, q, axis=0)) for q in (10, 50, 90)]
                fdf = pd.DataFrame({"Year": np.arange(1, len(ao[0]) + 1)})
                for lab, i_ in (("P90", 0), ("P50", 1), ("P10", 2)):
                    fdf[f"{lab} water (Mstb/d)"] = aw[i_]
                    fdf[f"{lab} gas (MMscf/d)"] = ag[i_]
                with np.errstate(divide="ignore", invalid="ignore"):
                    fdf["P50 water cut"] = np.nan_to_num(aw[1] / (ao[1] + aw[1]))
                    fdf["P50 GOR (scf/stb)"] = np.nan_to_num(ag[1] / ao[1] * 1000)
                ss.fluid_df = fdf
                st.dataframe(fdf.style.format(precision=2), hide_index=True, width="stretch")
            elif RC.get("couple_pvt") and IS_GAS:
                ui.insight("🧪 Gas field with PVT coupling: pressure from p/Z with the chosen Z-factor correlation. "
                           "CGR / WGR still come from the type-curve CSV when switched on.", C.ACCENT)
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.fan(t, RES["pressure"], start_dt, "#94A3B8", "Reservoir Pressure (p/Z)", "psia", quantity="Pressure"), "fl_gp")
                with b.container(border=True):
                    plot(C.fan(t, RES["z_t"], start_dt, C.GAS, "Gas Z-factor", "", quantity="Z"), "fl_gz")
            if RC.get("couple_pvt") and "gor" in RES:
                pass
            elif not IS_GAS:
                tc = ss.get("oil_tc")
                need = ["Normalized Cum Oil, MMstb"] + (["Water Cut, fr"] if CFG["calculate_water_cut"] else []) + (["GOR, scf/stb"] if CFG["calculate_gor"] else [])
                if tc is None:
                    ui.empty_state("📄", "Upload an oil type curve", "Setup → Modules → Oil type curve CSV.")
                elif [c_ for c_ in need if c_ not in tc.columns]:
                    st.error(f"Missing column(s): {', '.join(c_ for c_ in need if c_ not in tc.columns)}")
                else:
                    x = tc["Normalized Cum Oil, MMstb"].values
                    out = {}
                    a, b = st.columns(2, gap="medium")
                    if CFG["calculate_water_cut"]:
                        wcut = E.interp_type_curve(norm, x, tc["Water Cut, fr"].values, 0, 1)
                        wrate = prod * np.clip(wcut, 0, 0.99) / (1 - np.clip(wcut, 0, 0.99))
                        out["water"] = wrate
                        with a.container(border=True):
                            plot(C.fan(t, wcut * 100, start_dt, C.WATER, "Water cut (type curve)", "%"), "fl_wc")
                        with b.container(border=True):
                            plot(C.fan(t, wrate, start_dt, C.WATER, "Water rate", "Mstb/d"), "fl_wr")
                    a, b = st.columns(2, gap="medium")
                    if CFG["calculate_gor"]:
                        gor = E.interp_type_curve(norm, x, tc["GOR, scf/stb"].values, 0)
                        grate = prod * gor / 1000
                        out["gas"] = grate
                        with a.container(border=True):
                            plot(C.fan(t, gor, start_dt, C.GAS, "GOR (type curve)", "scf/stb"), "fl_gor")
                        with b.container(border=True):
                            plot(C.fan(t, grate, start_dt, C.GAS, "Associated gas rate", "MMscf/d"), "fl_gr")
                    if "water" in out and "gas" in out:
                        ao = [E.annualize(np.percentile(prod, q, axis=0)) for q in (10, 50)]
                        aw = [E.annualize(np.percentile(out["water"], q, axis=0)) for q in (10, 50)]
                        ag = [E.annualize(np.percentile(out["gas"], q, axis=0)) for q in (10, 50)]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            fdf = pd.DataFrame({"Year": np.arange(1, len(ao[0]) + 1),
                                                "P90 water (Mstb/d)": aw[0], "P50 water (Mstb/d)": aw[1],
                                                "P90 gas (MMscf/d)": ag[0], "P50 gas (MMscf/d)": ag[1],
                                                "P90 water cut": np.nan_to_num(aw[0] / (ao[0] + aw[0])),
                                                "P50 water cut": np.nan_to_num(aw[1] / (ao[1] + aw[1])),
                                                "P90 GOR (scf/stb)": np.nan_to_num(ag[0] / ao[0] * 1000),
                                                "P50 GOR (scf/stb)": np.nan_to_num(ag[1] / ao[1] * 1000)})
                        ss.fluid_df = fdf
                        st.dataframe(fdf.style.format(precision=2), hide_index=True, width="stretch")
            elif IS_GAS and (CFG["calculate_cgr"] or CFG["calculate_wgr"]):
                tc = ss.get("gas_tc")
                need = ["Normalized Cumulative Gas (Bcf)"] + (["CGR (bbl/MMscf)"] if CFG["calculate_cgr"] else []) + (["WGR (bbl/MMscf)"] if CFG["calculate_wgr"] else [])
                if tc is None:
                    ui.empty_state("📄", "Upload a gas type curve", "Setup → Modules → Gas type curve CSV.")
                elif [c_ for c_ in need if c_ not in tc.columns]:
                    st.error(f"Missing column(s): {', '.join(c_ for c_ in need if c_ not in tc.columns)}")
                else:
                    x = tc["Normalized Cumulative Gas (Bcf)"].values
                    if CFG["calculate_cgr"]:
                        cgr = E.interp_type_curve(norm, x, tc["CGR (bbl/MMscf)"].values, 0)
                        a, b = st.columns(2, gap="medium")
                        with a.container(border=True):
                            plot(C.fan(t, cgr, start_dt, C.GINJ, "CGR", "bbl/MMscf"), "fl_cgr")
                        with b.container(border=True):
                            plot(C.fan(t, prod * cgr / 1000, start_dt, C.OIL, "Condensate rate", "Mstb/d"), "fl_cr")
                    if CFG["calculate_wgr"]:
                        wgr = E.interp_type_curve(norm, x, tc["WGR (bbl/MMscf)"].values, 0)
                        a, b = st.columns(2, gap="medium")
                        with a.container(border=True):
                            plot(C.fan(t, wgr, start_dt, C.WATER, "WGR", "bbl/MMscf"), "fl_wgr")
                        with b.container(border=True):
                            plot(C.fan(t, prod * wgr / 1000, start_dt, C.WATER, "Water rate", "Mstb/d"), "fl_wgr_r")

    # ------------------------------------------------------------------ UNCERTAINTY
    with TABS["🎲 Uncertainty"]:
        a, b = st.columns(2, gap="medium")
        with a.container(border=True):
            plot(C.exceedance(incr[:, -1], C.ACCENT, "Incremental volume – probability of exceedance", UNIT_VOL), "un_exc")
        with b.container(border=True):
            plot(C.histogram(cum[:, -1], PCOL, f"Final cumulative {PROD_NAME.lower()}", UNIT_VOL), "un_hist")
        a, b = st.columns(2, gap="medium")
        with a.container(border=True):
            plot(C.lines(t, start_dt, {f"{lab} scenario ({incr[i_, -1]:,.1f})": incr[i_] for lab, i_ in RES["p_index"].items()},
                         "Representative scenarios · incremental", UNIT_VOL), "un_rep")
        with b.container(border=True):
            plot(C.histogram(RES["peak"], C.P10C, "Peak rate", UNIT_RATE), "un_peak")
        if CFG["calculate_tornado"]:
            with st.container(border=True):
                ui.section("🌪️", "Tornado – one-at-a-time sensitivity", "v4 proxy formula (fast screening, not a full re-simulation)")
                unit_lab, rate_lab, d_rate = {"Oil Field": ("Incremental oil (MMSTB)", "Initial oil rate", 3.0),
                                              "Gas Field": ("Incremental gas (Bcf)", "Initial gas rate", 30.0),
                                              "Oil Field with WI": ("Incremental oil with WI (MMSTB)", "Initial oil rate", 3.0),
                                              "Oil Field with WI & GI": ("Incremental oil with WI & GI (MMSTB)", "Initial oil rate", 3.0)}[FT]
                bm = st.radio("Base case", ["Mean of inputs", "Custom"], horizontal=True, key="wx_tor_mode")
                manual_sched = RC.get("adjust_schedule") or IS_WI
                if bm == "Mean of inputs":
                    if IS_WI:
                        nP = sum(w for _, w in RC["manual_producer_schedule"])
                    elif RC.get("adjust_schedule"):
                        nP = sum(w for _, w in RC["manual_schedule"])
                    else:
                        nP = float(np.mean(RC["num_producers"]))
                    base = {"num_producers": nP, "initial_rate": float(np.mean(RC["initial_rate"])),
                            "incremental_factor": float(np.mean(RC["incremental_factor"])),
                            "yearly_decline": float(np.mean(RC["yearly_decline"])), "b": float(np.mean(RC["arps_b"]))}
                    if not manual_sched:
                        base["drilling_duration"] = float(np.mean(RC["drilling_duration"]))
                else:
                    cc = st.columns(6)
                    base = {"num_producers": cc[0].number_input("Producers", value=30, key="wx_t1"),
                            "initial_rate": cc[1].number_input(rate_lab, value=d_rate, key="wx_t2"),
                            "incremental_factor": cc[2].number_input("Incremental factor", value=0.5, key="wx_t3"),
                            "yearly_decline": cc[3].number_input("Decline %", value=15.0, key="wx_t4"),
                            "b": cc[4].number_input("Arps b", value=0.3, key="wx_t5")}
                    if not manual_sched:
                        base["drilling_duration"] = cc[5].number_input("Drilling days", value=100, key="wx_t6")
                ranges = {"num_producers": (10, 50), "initial_rate": (d_rate / 2, d_rate * 2), "incremental_factor": (0.2, 1.0),
                          "yearly_decline": (5, 30), "b": (0.1, 0.5)}
                if not manual_sched:
                    ranges["drilling_duration"] = (30, 200)
                tres, b0 = E.tornado_proxy(base, ranges)
                plot(C.tornado(tres, f"{FT} tornado (base {b0:,.1f})", unit_lab), "un_tor")

    # ------------------------------------------------------------------ ECONOMICS
    with TABS["💰 Economics"]:
        if ECON is None:
            ui.empty_state("💤", "Economics is off", "Switch it on in Setup → Modules. It runs on the existing results, no re-run needed.")
        else:
            npv_all = ECON["npv"]
            irr_all = ECON["irr"]
            k = st.columns(5)
            n90, n50, n10 = E.pct(npv_all)
            ui.kpi(k[0], f"NPV{CFG['econ_discount']:.0f} · P50", fmt(n50, 0), "MM$", f"P90 <b>{fmt(n90, 0)}</b> · P10 <b>{fmt(n10, 0)}</b>", C.CASH)
            ui.kpi(k[1], "Chance NPV > 0", f"{np.mean(npv_all > 0):.0%}", "", f"over <b>{N:,}</b> scenarios", C.OIL if np.mean(npv_all > 0) >= 0.5 else C.P90C)
            ui.kpi(k[2], "IRR · P50", fmt(np.nanmedian(irr_all) * 100) if np.any(np.isfinite(irr_all)) else "–", "%", "per-scenario IRR", C.ACCENT)
            cP = ECON["cases"]["P50"]
            ui.kpi(k[3], "Discounted payback", fmt(cP["dpp"]), "yr", f"P50 case · simple <b>{fmt(cP['spp'])}</b> yr", C.P10C)
            ui.kpi(k[4], "Undiscounted cash · P50 case", fmt(cP["cum_cash"][-1], 0), "MM$", "life-of-project", C.WATER)
            st.write("")
            a, b = st.columns(2, gap="medium")
            with a.container(border=True):
                plot(C.exceedance(npv_all, C.CASH, f"NPV{CFG['econ_discount']:.0f} – probability of exceedance", "MM$"), "ec_exc")
            with b.container(border=True):
                case = st.segmented_control("Case", ["P90", "P50", "P10"], default="P50", key="wx_ecase") or "P50"
                cc = ECON["cases"][case]
                plot(C.cash_profile(np.arange(0, len(cc["cash"])), cc["cash"], cc["cum_disc"], f"{case} case cash flow"), "ec_cf")
            a, b = st.columns(2, gap="medium")
            with a.container(border=True):
                plot(C.waterfall(["Revenue", "Royalty", "OPEX", "Water", "Wells", "Up-front CAPEX", "Net cash"],
                                 [cc["revenue"].sum(), -cc["royalty"].sum(), -cc["opex"].sum(), -cc["water_cost"].sum(),
                                  -cc["well_capex"].sum(), -CFG["econ_capex"], 0], f"{case} case value bridge (undiscounted)"), "ec_wf")
            with b.container(border=True):
                plot(C.histogram(npv_all, C.CASH, "NPV distribution", "MM$"), "ec_hist")
            with st.container(border=True):
                ui.section("📑", "Case summary", "Representative P90 / P50 / P10 scenarios")
                summ = pd.DataFrame({
                    "Metric": [f"NPV{CFG['econ_discount']:.0f} (MM$)", "Undiscounted cash flow (MM$)", "IRR (%)",
                               "Discounted payback (yr)", "Simple payback (yr)", "Wells drilled"],
                    **{lab: [ECON["cases"][lab]["npv"], ECON["cases"][lab]["cum_cash"][-1],
                             (ECON["cases"][lab]["irr"] or np.nan) * 100,
                             ECON["cases"][lab]["dpp"] if ECON["cases"][lab]["dpp"] is not None else np.nan,
                             ECON["cases"][lab]["spp"] if ECON["cases"][lab]["spp"] is not None else np.nan,
                             int(ECON["cases"][lab]["producers"].sum() + ECON["cases"][lab]["injectors"].sum())]
                       for lab in ("P90", "P50", "P10")}})
                st.dataframe(summ.style.format(precision=1, subset=["P90", "P50", "P10"]), hide_index=True, width="stretch")
                yr_df = pd.DataFrame({"Year": cc["years"], "Calendar": sd0.year + cc["years"] - 1,
                                      f"Volume ({UNIT_VOL})": cc["volume"], "Revenue (MM$)": cc["revenue"],
                                      "Royalty (MM$)": cc["royalty"], "OPEX (MM$)": cc["opex"], "Water (MM$)": cc["water_cost"],
                                      "Well CAPEX (MM$)": cc["well_capex"], "Producers drilled": cc["producers"],
                                      "Injectors drilled": cc["injectors"], "Cash flow (MM$)": cc["cash"][1:],
                                      "Cum. discounted (MM$)": cc["cum_disc"][1:]})
                ss.econ_df = yr_df
                st.markdown(f"**{case} case – yearly**")
                st.dataframe(yr_df.style.format(precision=2), hide_index=True, width="stretch")
                with st.expander("Well start dates per year (P90 / P50 / P10)"):
                    rows = {}
                    for lab in ("P90", "P50", "P10"):
                        sch = RES["runs"][RES["p_index"][lab]]["schedule"]
                        for w in sch:
                            y = int(w["start"]) + 1
                            rows.setdefault(y, {lab_: [] for lab_ in ("P90", "P50", "P10")})[lab].append(
                                f"{w['well']} {(start_dt + timedelta(days=w['start'] * 365.25)):%Y-%m-%d}")
                    wd = pd.DataFrame([{"Year": y, **{f"{lab} wells": len(v[lab]) for lab in v}, **{f"{lab} starts": ", ".join(v[lab]) for lab in v}}
                                       for y, v in sorted(rows.items())])
                    st.dataframe(wd, hide_index=True, width="stretch")

    # ------------------------------------------------------------------ EXPORT
    with TABS["📤 Export"]:
        dates = [start_dt + timedelta(days=x * 365.25) for x in t]
        tot = pd.DataFrame({"Date": np.tile(dates, N), "Scenario": np.repeat(np.arange(1, N + 1), len(t)),
                            f"Rate ({UNIT_RATE})": prod.ravel(), f"Cumulative ({UNIT_VOL})": cum.ravel(),
                            f"Incremental ({UNIT_VOL})": incr.ravel()})
        pct_df = pd.DataFrame({"Date": dates})
        for nm, arr in ((f"rate ({UNIT_RATE})", prod), (f"cumulative ({UNIT_VOL})", cum), (f"incremental ({UNIT_VOL})", incr)):
            p9, p5, p1 = E.pct(arr)
            pct_df[f"P90 {nm}"], pct_df[f"P50 {nm}"], pct_df[f"P10 {nm}"] = p9, p5, p1
        files = {"percentiles.csv": pct_df, "total_results.csv": tot}
        for key_, nm in (("ann_df", "annualised.csv"), ("ye_df", "year_end.csv"), ("econ_df", "economics_yearly.csv"),
                         ("cmp_df", "scheme_comparison.csv"), ("fluid_df", "fluids_annual.csv")):
            if ss.get(key_) is not None:
                files[nm] = ss[key_]
        a, b = st.columns([1, 1.2], gap="medium")
        with a.container(border=True):
            ui.section("📦", "Download", "CSV tables and the project file")
            if CFG["export_csvs"]:
                for nm, df in files.items():
                    st.download_button(f"⬇ {nm}", df.to_csv(index=False).encode(), nm, "text/csv", width="stretch", key=f"dl_{nm}")
                if st.button("Prepare well-by-well results (large)", width="stretch"):
                    recs = []
                    for s_i, (sc_, r) in enumerate(zip(RES["scenarios"], RES["runs"])):
                        for w, q in zip([w for w in r["schedule"] if E._kind(w["well"]) == "P"], r["well_prod"]):
                            cw = np.cumsum(q * dt) / 1000
                            m = q > 0
                            if m.any():
                                recs.append(pd.DataFrame({"Date": np.array(dates)[m], "Scenario": s_i + 1, "Well": w["well"],
                                                          f"Rate ({UNIT_RATE})": q[m], f"Cumulative ({UNIT_VOL})": cw[m],
                                                          f"Incremental ({UNIT_VOL})": cw[m] * sc_.get("incremental_factor", 1.0)}))
                    ss.well_csv = pd.concat(recs).to_csv(index=False).encode() if recs else b""
                if ss.get("well_csv"):
                    st.download_button("⬇ well_results.csv", ss.well_csv, "well_results.csv", "text/csv", width="stretch")
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for nm, df in files.items():
                        z.writestr(nm, df.to_csv(index=False))
                    z.writestr("project.json", json.dumps(payload, indent=2))
                st.download_button("⬇ Everything (.zip)", buf.getvalue(), f"{fname}_results.zip", "application/zip",
                                   type="primary", width="stretch")
            else:
                st.caption("CSV export is switched off in Setup → Modules.")
            st.download_button("⬇ Project file (.json)", json.dumps(payload, indent=2).encode(), f"{fname}.json",
                               "application/json", width="stretch", key="dl_proj2")
        with b.container(border=True):
            ui.section("👀", "Preview", "P90 / P50 / P10 time series")
            st.dataframe(pct_df.style.format(precision=2, subset=pct_df.columns[1:]), hide_index=True, width="stretch", height=420)

# =============================================================================
# PVT / REL PERM / MATERIAL BALANCE / GUIDE (work without a simulation run)
# =============================================================================
def pnum(label, key, lo=None, hi=None, step=None, box=st, fmt=None, help=None):
    v = float(CFG.get(key, DEFAULTS[key]))
    if lo is not None:
        v = min(max(v, lo), hi)
    CFG[key] = float(box.number_input(label, min_value=lo, max_value=hi, value=v, step=step, key=f"we_{key}", format=fmt, help=help))
    return CFG[key]


def _apply_preset(src_key, presets, prefix_map):
    name = ss.get(src_key)
    pr = presets.get(name, {})
    for k, v in prefix_map(pr).items():
        ss.cfg[k] = v
        for pre in ("we_", "ws_", "wn_", "wt_"):
            ss.pop(f"{pre}{k}", None)


def _fluid_map(pr):
    return {"pvt_api": pr.get("api"), "pvt_sg_gas": pr.get("sg_gas"), "pvt_rsi": pr.get("rsi"), "pvt_temp": pr.get("temp"),
            **({"pvt_pseudo": "Standing (condensate)"} if "condensate" in str(ss.get("wt_pvt_fluid", "")).lower() else
               {"pvt_pseudo": "Sutton (natural gas)"})}


def _rp_map(pr):
    return dict(pr)


PI_MID = float(np.mean(CFG["initial_pressure_range"]))
PRM = PV.params_from_cfg(CFG)

with TABS["🧪 PVT"]:
    kinds = "gas" if IS_GAS else "oil"
    fl_opts = [n for n, v in PV.FLUID_PRESETS.items() if v["kind"] == kinds]
    if CFG.get("pvt_fluid") not in fl_opts:
        CFG["pvt_fluid"] = fl_opts[0]
    left, right = st.columns([1, 2.3], gap="medium")
    with left.container(border=True):
        ui.section("🧪", "Fluid & correlations", "Defaults are ready – change anything")
        CFG["pvt_fluid"] = st.selectbox("Fluid type (preset)", fl_opts, index=fl_opts.index(CFG["pvt_fluid"]), key="wt_pvt_fluid",
                                        on_change=_apply_preset, args=("wt_pvt_fluid", PV.FLUID_PRESETS, _fluid_map))
        st.caption(PV.FLUID_PRESETS[CFG["pvt_fluid"]]["note"])
        a, b = st.columns(2)
        if not IS_GAS:
            pnum("Oil gravity (°API)", "pvt_api", 5.0, 70.0, 0.5, box=a)
            pnum("Solution GOR Rsi (scf/stb)", "pvt_rsi", 0.0, 5000.0, 10.0, box=b)
        pnum("Gas gravity γg (air = 1)", "pvt_sg_gas", 0.55, 1.8, 0.01, box=a)
        pnum("Reservoir temperature (°F)", "pvt_temp", 60.0, 400.0, 1.0, box=b)
        pnum("Water salinity (wt % NaCl)", "pvt_salinity", 0.0, 26.0, 0.5, box=a)
        pnum("Max pressure for tables (psia)", "pvt_pmax", 1000.0, 15000.0, 100.0, box=b)
        with st.expander("Non-hydrocarbons (mole fraction)"):
            n1, n2, n3 = st.columns(3)
            pnum("CO₂", "pvt_co2", 0.0, 0.5, 0.01, box=n1)
            pnum("H₂S", "pvt_h2s", 0.0, 0.5, 0.01, box=n2)
            pnum("N₂", "pvt_n2", 0.0, 0.5, 0.01, box=n3)
        st.markdown("**Active correlations** (used in the prediction)")
        if not IS_GAS:
            choice("Pb / Rs / Bo", "pvt_oil_corr", PV.OIL_CORRS, radio=False)
            choice("Dead-oil viscosity", "pvt_dead_visc", PV.DEAD_VISC, radio=False)
        choice("Z-factor", "pvt_z_corr", PV.Z_CORRS, radio=False)
        choice("Pseudo-critical properties", "pvt_pseudo", PV.PSEUDO, radio=False)
        _others = ([c_ for c_ in PV.OIL_CORRS if c_ != CFG["pvt_oil_corr"]] if not IS_GAS else []) + \
                  [z_ for z_ in PV.Z_CORRS if z_ != CFG["pvt_z_corr"]] + \
                  ([d_ for d_ in PV.DEAD_VISC if d_ != CFG["pvt_dead_visc"]] if not IS_GAS else [])
        PVT_SHOW = set(st.multiselect("Compare with other correlations (plots)", list(dict.fromkeys(_others)), default=[],
                                      key="wx_pvt_cmp", help="Plots show only the active correlation unless you add others here."))
        with st.expander("Rock & water compressibility"):
            pnum("Formation compressibility cf (1/psi)", "pvt_cf", 0.0, 1e-4, 1e-7, fmt="%.2e")
            pnum("Water compressibility cw (1/psi)", "pvt_cw", 0.0, 1e-4, 1e-7, fmt="%.2e")
    PRM = PV.params_from_cfg(CFG)
    pgrid = PV.grid(max(PRM["pmax"], 1.2 * max(CFG["initial_pressure_range"])))
    with right:
        try:
            if IS_GAS:
                gt = PV.gas_table(pgrid, **PRM)
                zi = float(np.interp(PI_MID, pgrid, gt["z"]))
                k = st.columns(4)
                ppc, tpc = PV.pseudo_critical(PRM["sg_gas"], PRM["pseudo"], PRM["co2"], PRM["h2s"], PRM["n2"])
                ui.kpi(k[0], "Z at mid Pi", f"{zi:.3f}", "", f"Pi <b>{PI_MID:,.0f}</b> psia", C.GAS, small=True)
                ui.kpi(k[1], "Bg at mid Pi", f"{np.interp(PI_MID, pgrid, gt['bg_cf']) * 1000:.3f}", "rcf/Mscf", "", C.GINJ, small=True)
                ui.kpi(k[2], "Gas viscosity", f"{np.interp(PI_MID, pgrid, gt['mug']):.4f}", "cp", "Lee-Gonzalez-Eakin", C.ACCENT, small=True)
                ui.kpi(k[3], "Pseudo-criticals", f"{ppc:,.0f}", "psia", f"Tpc <b>{tpc:,.0f} °R</b>", C.P10C, small=True)
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    zc = PV.compare_z(pgrid, **{k_: PRM[k_] for k_ in ("temp", "sg_gas", "pseudo", "co2", "h2s", "n2")})
                    zc = {m: v for m, v in zc.items() if m == PRM["z_corr"] or m in PVT_SHOW}
                    plot(C.xy({m: (pgrid, z_) for m, z_ in zc.items()}, "Z-factor", "Pressure (psia)", "Z",
                              widths={PRM["z_corr"]: 4}, vlines=[(PI_MID, "Pi", C.MUTED)]), "pvt_z")
                with b.container(border=True):
                    plot(C.xy({"Bg (rcf/Mscf)": (pgrid, gt["bg_cf"] * 1000)}, "Gas formation volume factor", "Pressure (psia)", "rcf/Mscf",
                              colors={"Bg (rcf/Mscf)": C.GAS}, logy=True), "pvt_bg")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.xy({"μg": (pgrid, gt["mug"])}, "Gas viscosity (Lee-Gonzalez-Eakin)", "Pressure (psia)", "cp", colors={"μg": C.GINJ}), "pvt_mug")
                with b.container(border=True):
                    plot(C.xy({"p/Z": (pgrid, gt["p_z"])}, "p/Z vs pressure", "Pressure (psia)", "psia", colors={"p/Z": C.P10C}), "pvt_pz")
                tab_df = pd.DataFrame({"Pressure (psia)": pgrid, "Z": gt["z"], "Bg (rb/scf)": gt["bg"], "Bg (rcf/scf)": gt["bg_cf"],
                                       "Eg (scf/rcf)": gt["eg"], "μg (cp)": gt["mug"], "ρg (lb/ft³)": gt["rho_g"], "p/Z": gt["p_z"],
                                       "Bw (rb/stb)": gt["bw"], "μw (cp)": gt["muw"]})
            else:
                ot = PV.oil_table(pgrid, **PRM)
                pb = ot["pb"]
                k = st.columns(5)
                ui.kpi(k[0], "Bubble point Pb", f"{pb:,.0f}", "psia", f"{PRM['oil_corr']}", C.GAS, small=True)
                ui.kpi(k[1], "Bob", f"{np.interp(pb, pgrid, ot['bo']):.3f}", "rb/stb", f"at Pi <b>{np.interp(PI_MID, pgrid, ot['bo']):.3f}</b>", C.OIL, small=True)
                ui.kpi(k[2], "Oil viscosity at Pi", f"{np.interp(PI_MID, pgrid, ot['muo']):.2f}", "cp", f"dead oil <b>{ot['mu_od']:.2f}</b> cp", C.ACCENT, small=True)
                ui.kpi(k[3], "Z at Pi", f"{np.interp(PI_MID, pgrid, ot['z']):.3f}", "", f"{PRM['z_corr']}", C.P10C, small=True)
                state = "undersaturated" if PI_MID > pb else "saturated (gas cap likely)"
                ui.kpi(k[4], "Reservoir state", "Under-sat." if PI_MID > pb else "Saturated", "", f"Pi {PI_MID:,.0f} vs Pb {pb:,.0f}: {state}",
                       C.OIL if PI_MID > pb else C.GINJ, small=True)
                cmp_ = PV.compare_oil(pgrid, **PRM)
                cmp_ = {c_: v for c_, v in cmp_.items() if c_ == PRM["oil_corr"] or c_ in PVT_SHOW}
                wid = {PRM["oil_corr"]: 4.2}
                vl = [(PI_MID, "Pi", C.MUTED)]
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.xy({f"{c_} (Pb {v['pb']:,.0f})": (pgrid, v["rs"]) for c_, v in cmp_.items()}, "Solution GOR Rs",
                              "Pressure (psia)", "scf/stb", widths={f"{PRM['oil_corr']} (Pb {cmp_[PRM['oil_corr']]['pb']:,.0f})": 4.2}, vlines=vl), "pvt_rs")
                with b.container(border=True):
                    plot(C.xy({c_: (pgrid, v["bo"]) for c_, v in cmp_.items()}, "Oil FVF Bo", "Pressure (psia)", "rb/stb",
                              widths=wid, vlines=vl), "pvt_bo")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    mus = {}
                    for dv in [d_ for d_ in PV.DEAD_VISC if d_ == PRM["dead_visc"] or d_ in PVT_SHOW]:
                        tt_ = PV.oil_table(pgrid, **{**PRM, "dead_visc": dv})
                        mus[f"{dv} dead-oil basis" if len(PVT_SHOW) else "μo"] = (pgrid, tt_["muo"])
                    plot(C.xy(mus, "Oil viscosity μo", "Pressure (psia)", "cp", subtitle="Beggs-Robinson live oil, Vasquez-Beggs above Pb",
                              widths={f"{PRM['dead_visc']} dead-oil basis": 4.2}, vlines=[(pb, "Pb", C.GAS)]), "pvt_muo")
                with b.container(border=True):
                    zc = PV.compare_z(pgrid, **{k_: PRM[k_] for k_ in ("temp", "sg_gas", "pseudo", "co2", "h2s", "n2")})
                    zc = {m: v for m, v in zc.items() if m == PRM["z_corr"] or m in PVT_SHOW}
                    plot(C.xy({m: (pgrid, z_) for m, z_ in zc.items()}, "Gas Z-factor", "Pressure (psia)", "Z",
                              widths={PRM["z_corr"]: 4.2}), "pvt_z")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    plot(C.xy({"Bg (rb/Mscf)": (pgrid, ot["bg"] * 1000), "Bt (rb/stb)": (pgrid, ot["bt"])}, "Gas FVF and total (two-phase) FVF",
                              "Pressure (psia)", "", colors={"Bg (rb/Mscf)": C.GAS, "Bt (rb/stb)": C.OIL}, logy=True,
                              vlines=[(pb, "Pb", C.GAS)]), "pvt_bg")
                with b.container(border=True):
                    plot(C.xy({"μg (cp ×100)": (pgrid, ot["mug"] * 100), "μw (cp)": (pgrid, ot["muw"]), "Bw (rb/stb)": (pgrid, ot["bw"])},
                              "Gas viscosity, water viscosity and Bw", "Pressure (psia)", "", colors={"μg (cp ×100)": C.GINJ, "μw (cp)": C.WATER,
                                                                                                    "Bw (rb/stb)": C.P10C}), "pvt_w")
                tab_df = pd.DataFrame({"Pressure (psia)": pgrid, "Rs (scf/stb)": ot["rs"], "Bo (rb/stb)": ot["bo"], "Bt (rb/stb)": ot["bt"],
                                       "co (1/psi)": ot["co"], "μo (cp)": ot["muo"], "ρo (lb/ft³)": ot["rho_o"], "Z": ot["z"],
                                       "Bg (rb/scf)": ot["bg"], "μg (cp)": ot["mug"], "Bw (rb/stb)": ot["bw"], "μw (cp)": ot["muw"]})
            with st.container(border=True):
                ui.section("📋", "PVT table (active correlations)", "Download for simulators or spreadsheets")
                st.dataframe(tab_df.iloc[::8].style.format(precision=4), hide_index=True, width="stretch", height=300)
                st.download_button("⬇ pvt_table.csv", tab_df.to_csv(index=False).encode(), "pvt_table.csv", "text/csv", key="dl_pvt")
        except (FloatingPointError, ValueError, ZeroDivisionError) as exc:
            st.error(f"PVT inputs are outside the range of the correlations: {exc}")

with TABS["📈 Rel Perm"]:
    RPP = RP.params_from_cfg(CFG)
    left, right = st.columns([1, 2.3], gap="medium")
    with left.container(border=True):
        ui.section("📈", "Relative permeability", "Corey or LET · water-oil and gas-oil")
        choice("Model", "rp_model", RP.MODELS)
        CFG["rp_wettability"] = st.selectbox("Wettability preset", list(RP.WETTABILITY), index=list(RP.WETTABILITY).index(CFG.get("rp_wettability", "Water-wet")),
                                             key="wt_rp_wettability", on_change=_apply_preset, args=("wt_rp_wettability", RP.WETTABILITY, _rp_map))
        st.markdown("**Water–oil**")
        a, b = st.columns(2)
        pnum("Swc", "rp_swc", 0.0, 0.6, 0.01, box=a)
        pnum("Sorw", "rp_sorw", 0.0, 0.6, 0.01, box=b)
        pnum("krw @ Sorw", "rp_krw_max", 0.01, 1.0, 0.01, box=a)
        pnum("kro @ Swc", "rp_kro_max", 0.01, 1.0, 0.01, box=b)
        if CFG["rp_model"] == "LET":
            c_ = st.columns(3)
            for i_, (kk, lab) in enumerate((("rp_lw", "Lw"), ("rp_ew", "Ew"), ("rp_tw", "Tw"), ("rp_lo", "Lo"), ("rp_eo", "Eo"), ("rp_to", "To"))):
                pnum(lab, kk, 0.1, 20.0, 0.1, box=c_[i_ % 3])
        else:
            pnum("Corey nw", "rp_nw", 0.5, 8.0, 0.1, box=a)
            pnum("Corey no", "rp_no", 0.5, 8.0, 0.1, box=b)
        st.markdown("**Gas–oil**")
        a, b = st.columns(2)
        pnum("Sgc", "rp_sgc", 0.0, 0.4, 0.01, box=a)
        pnum("Sorg", "rp_sorg", 0.0, 0.6, 0.01, box=b)
        pnum("krg @ Sorg", "rp_krg_max", 0.01, 1.0, 0.01, box=a)
        if CFG["rp_model"] == "LET":
            c_ = st.columns(3)
            for i_, (kk, lab) in enumerate((("rp_lg", "Lg"), ("rp_eg", "Eg"), ("rp_tg", "Tg"), ("rp_log", "Log"), ("rp_eog", "Eog"), ("rp_tog", "Tog"))):
                pnum(lab, kk, 0.1, 20.0, 0.1, box=c_[i_ % 3])
        else:
            pnum("Corey ng", "rp_ng", 0.5, 8.0, 0.1, box=b)
            pnum("Corey nog", "rp_nog", 0.5, 8.0, 0.1, box=a)
        st.markdown("**Heterogeneity**")
        pnum("Dykstra-Parsons V", "rp_vdp", 0.0, 0.95, 0.01,
             help="0 = homogeneous (sharp breakthrough). 0.5–0.8 typical: high-k layers break through first, so water cut rises gradually.")
    RPP = RP.params_from_cfg(CFG)
    with right:
        if RPP["rp_swc"] + RPP["rp_sorw"] >= 0.95 or RPP["rp_swc"] + RPP["rp_sorg"] + RPP["rp_sgc"] >= 0.95:
            st.error("End-point saturations leave no movable oil.")
        else:
            try:
                ot_ = PV.oil_table(np.array([PI_MID]), **PRM) if not IS_GAS else None
                muo_ = float(ot_["muo"][0]) if ot_ is not None else float(np.mean(CFG["wf_muo_range"]))
                muw_ = float(PV.water_visc(PI_MID, PRM["temp"], PRM["salinity"]))
            except (FloatingPointError, ValueError):
                muo_, muw_ = float(np.mean(CFG["wf_muo_range"])), float(CFG["wf_muw"])
            bl = RP.buckley_leverett(RPP, muo_, muw_)
            k = st.columns(5)
            ui.kpi(k[0], "End-point mobility M", f"{bl['M']:.2f}", "", "≤ 1 favourable", C.OIL if bl["M"] <= 1 else C.P90C, small=True)
            ui.kpi(k[1], "Front saturation Swf", f"{bl['swf']:.3f}", "", f"fw at front <b>{bl['fwf']:.2f}</b>", C.WATER, small=True)
            ui.kpi(k[2], "Avg Sw at breakthrough", f"{bl['sw_bt']:.3f}", "", f"PVI_bt <b>{bl['pvi_bt']:.2f}</b>", C.ACCENT, small=True)
            ui.kpi(k[3], "E_D at breakthrough", f"{bl['ed_bt']:.0%}", "", f"max E_D <b>{bl['ed_max']:.0%}</b>", C.P10C, small=True)
            ui.kpi(k[4], "Viscosities", f"{muo_:.2f}", "cp oil", f"water <b>{muw_:.2f}</b> cp (from 🧪 PVT)", C.GINJ, small=True)
            sw = np.linspace(RPP["rp_swc"], 1 - RPP["rp_sorw"], 200)
            krw, kro = RP.kr_water_oil(sw, RPP)
            sg = np.linspace(0, 1 - RPP["rp_swc"] - RPP["rp_sorg"], 200)
            krg, krog = RP.kr_gas_oil(sg, RPP)
            a, b = st.columns(2, gap="medium")
            with a.container(border=True):
                plot(C.xy({"krw": (sw, krw), "krow": (sw, kro)}, "Water–oil relative permeability", "Sw", "kr",
                          colors={"krw": C.WATER, "krow": C.OIL}), "rp_wo")
            with b.container(border=True):
                plot(C.xy({"krg": (sg, krg), "krog": (sg, krog)}, "Gas–oil relative permeability (at Swc)", "Sg", "kr",
                          colors={"krg": C.GAS, "krog": C.OIL}), "rp_go")
            a, b = st.columns(2, gap="medium")
            with a.container(border=True):
                tang = np.array([RPP["rp_swc"], bl["sw_bt"]])
                plot(C.xy({"fw": (bl["sw"], bl["fw"]), "Welge tangent": (tang, [0, 1]), "Front": ([bl["swf"]], [bl["fwf"]])},
                          "Fractional flow & Welge tangent", "Sw", "fw", colors={"fw": C.WATER, "Welge tangent": C.P90C, "Front": C.P90C},
                          dashes={"Welge tangent": "dash"}, modes={"Front": "markers"}, markers={"Front": 11},
                          vlines=[(bl["sw_bt"], "Sw̄ at BT", C.MUTED)]), "rp_fw")
            with b.container(border=True):
                prof = {}
                for pv_ in (0.1, 0.25, 0.4):
                    m_ = bl["sw"] >= bl["swf"]
                    xd = pv_ * bl["dfw"][m_]
                    sw_ = bl["sw"][m_]
                    o_ = np.argsort(xd)
                    xd_, sw_ = xd[o_], sw_[o_]
                    xf = pv_ * bl["fwf"] / max(bl["swf"] - RPP["rp_swc"], 1e-9)
                    x_all = np.concatenate([[0], xd_[xd_ <= xf], [xf, xf, 1.0]])
                    y_all = np.concatenate([[1 - RPP["rp_sorw"]], sw_[xd_ <= xf], [bl["swf"], RPP["rp_swc"], RPP["rp_swc"]]])
                    prof[f"PVI {pv_:.2f}"] = (np.clip(x_all, 0, 1), y_all)
                plot(C.xy(prof, "Buckley-Leverett saturation profiles", "Dimensionless distance x/L", "Sw"), "rp_prof")
            with st.container(border=True):
                wct = RP.layered_wc_table(bl, RPP["rp_swc"], RPP["rp_vdp"])
                homog = RP.layered_wc_table(bl, RPP["rp_swc"], 0.0)
                plot(C.xy({f"Layered (V = {RPP['rp_vdp']:.2f})": (wct["ed"] * 100, wct["wc"] * 100),
                           "Homogeneous": (homog["ed"] * 100, homog["wc"] * 100)},
                          "Water cut vs recovery of the contacted oil", "Recovery of contacted STOIIP (%)",
                          "Water cut (%)", subtitle="This curve drives the coupled water-cut forecast", colors={f"Layered (V = {RPP['rp_vdp']:.2f})": C.WATER, "Homogeneous": C.MUTED},
                          dashes={"Homogeneous": "dot"}, height=360), "rp_wcr")

with TABS["⚖️ Material Balance"]:
    lk_mb = E.pvt_lookup(CFG)
    left, right = st.columns([1, 2.3], gap="medium")
    with left.container(border=True):
        ui.section("⚖️", "Material balance", "Havlena-Odeh (oil) · p/Z (gas)")
        src = st.radio("History data", ["Demo (synthetic)", "Upload CSV", "Edit table"], horizontal=False, key="wx_mb_src")
        pi_mb = st.number_input("Initial pressure Pi (psia)", 500.0, 15000.0, PI_MID, 10.0, key="wx_mb_pi")
        if not IS_GAS:
            m_mb = st.number_input("Gas-cap ratio m", 0.0, 3.0, float(CFG.get("cp_gascap_m", 0.0)), 0.01, key="wx_mb_m")
            n_known = st.number_input("Known STOIIP (MMSTB, 0 = fit)", 0.0, 1e5, 0.0, 10.0, key="wx_mb_n")
        st.caption("CSV columns: Time (yr), Pressure (psia), Np (MMstb), Gp (Bscf), Wp (MMstb), Wi (MMstb), Gi (Bscf). "
                   "Gas fields need only Time, Pressure, Gp.")
        if src == "Demo (synthetic)":
            ts = np.arange(0.5, 8.01, 0.5)
            if IS_GAS:
                g_true = float(np.mean(CFG["ogiip_range"]))
                gp_ = g_true * 0.06 * ts
                pr_ = E.MB.forward_gas(np.array([g_true]), gp_[None, :], np.array([pi_mb]), lk_mb)[0]
                pr_ = pr_ * (1 + 0.006 * np.sin(ts * 3.1))
                hist = pd.DataFrame({"Time": ts, "Pressure": pr_, "Gp": gp_})
                st.caption(f"Demo: OGIIP {g_true:,.0f} Bcf produced at 6 %/yr.")
            else:
                n_true = float(np.mean(CFG["stoiip_range"]))
                np_ = n_true * 0.012 * ts
                rp_ = RP.params_from_cfg(CFG)
                fw_ = E.MB.forward_oil(np.array([n_true]), np_[None, :], np.zeros((1, len(ts))), np.zeros((1, len(ts))),
                                       np.zeros((1, len(ts))), np.array([pi_mb]), lk_mb, rp_, aq=0.0)
                pr_ = fw_["pressure"][0] * (1 + 0.0015 * np.sin(ts * 2.7))
                hist = pd.DataFrame({"Time": ts, "Pressure": pr_, "Np": np_, "Gp": fw_["gp"][0] / 1000.0,
                                     "Wp": 0.02 * np_ * np.clip(ts - 3, 0, None), "Wi": 0 * ts, "Gi": 0 * ts})
                st.caption(f"Demo: volumetric reservoir with STOIIP {n_true:,.0f} MMSTB generated from the 🧪 PVT tab – the fit should "
                           "recover it. Upload your own history to replace it.")
        elif src == "Upload CSV":
            f = st.file_uploader("History CSV", type=["csv"], key="wx_mb_csv")
            hist = pd.read_csv(f) if f is not None else None
        else:
            base = ss.get("mb_hist")
            if base is None:
                base = pd.DataFrame({"Time": [1.0, 2.0, 3.0, 4.0], "Pressure": [PI_MID * 0.95, PI_MID * 0.9, PI_MID * 0.86, PI_MID * 0.82],
                                     "Np": [5.0, 10.0, 15.0, 20.0], "Gp": [3.0, 6.0, 9.5, 13.0], "Wp": [0.0, 0.1, 0.3, 0.6],
                                     "Wi": [0.0] * 4, "Gi": [0.0] * 4}) if not IS_GAS else \
                    pd.DataFrame({"Time": [1.0, 2.0, 3.0, 4.0], "Pressure": [PI_MID * 0.94, PI_MID * 0.88, PI_MID * 0.82, PI_MID * 0.76],
                                  "Gp": [40.0, 80.0, 120.0, 160.0]})
            hist = st.data_editor(base, num_rows="dynamic", hide_index=True, key="wd_mb_hist", width="stretch")
    with right:
        if hist is None or len(hist) < 2:
            ui.empty_state("📄", "Add history", "Upload a CSV or edit the table (at least two points).")
        elif IS_GAS:
            try:
                g = E.MB.gas_pz(hist, lk_mb, pi_mb)
                k = st.columns(3)
                ui.kpi(k[0], "OGIIP from p/Z", fmt(g["G"]), "Bcf", "straight-line extrapolation to p/Z = 0", C.GAS, small=True)
                ui.kpi(k[1], "OGIIP from Havlena-Odeh", fmt(g["G_havlena"]), "Bcf", "F = G·Eg through origin", C.ACCENT, small=True)
                ui.kpi(k[2], "Input OGIIP (mid)", fmt(float(np.mean(CFG["ogiip_range"]))), "Bcf", "Setup → Volumes", C.MUTED, small=True)
                a, b = st.columns(2, gap="medium")
                xs = np.linspace(0, g["G"] if np.isfinite(g["G"]) else g["gp"].max() * 2, 50)
                with a.container(border=True):
                    plot(C.xy({"History": (g["gp"], g["pz"]), "Straight line": (xs, g["intercept"] + g["slope"] * xs)}, "p/Z vs cumulative gas",
                              "Gp (Bcf)", "p/Z (psia)", modes={"History": "markers"}, colors={"History": C.GAS, "Straight line": C.P50C},
                              dashes={"Straight line": "dash"}), "mb_pz")
                with b.container(border=True):
                    plot(C.xy({"History": (g["Eg"], g["F"]), "Fit": (g["Eg"], g["G_havlena"] * 1000 * g["Eg"])}, "Havlena-Odeh: F vs Eg",
                              "Eg (rb/scf)", "F (MMrb)", modes={"History": "markers"}, colors={"History": C.GAS, "Fit": C.P50C},
                              dashes={"Fit": "dash"}), "mb_ho_g")
            except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
                st.error(f"Could not run p/Z: {exc}")
        else:
            try:
                rp_ = RP.params_from_cfg(CFG)
                h = E.MB.havlena_odeh(hist, lk_mb, pi_mb, m_mb, rp_["rp_swc"], CFG["pvt_cf"], CFG["pvt_cw"], n_known or None)
                k = st.columns(4)
                ui.kpi(k[0], "STOIIP from MB", fmt(h["N_fit"]), "MMSTB", f"R² <b>{h['r2']:.3f}</b>" if np.isfinite(h["r2"]) else "", C.OIL, small=True)
                ui.kpi(k[1], "Input STOIIP (mid)", fmt(float(np.mean(CFG["stoiip_range"]))), "MMSTB", "Setup → Volumes", C.MUTED, small=True)
                camp = h["campbell"][np.isfinite(h["campbell"])]
                trend = (camp[-1] - camp[0]) / max(abs(camp[0]), 1e-9) if len(camp) > 1 else 0.0
                ui.kpi(k[2], "Campbell trend", f"{trend:+.0%}", "", "rising ⇒ water influx / unaccounted energy" if trend > 0.05 else "flat ⇒ volumetric", C.WATER, small=True)
                dlast = {kk: float(v[-1]) for kk, v in h["drive"].items()}
                top = max(dlast, key=dlast.get)
                ui.kpi(k[3], "Main drive (last point)", top.split(" (")[0], "", f"<b>{dlast[top]:.0%}</b> of withdrawal", C.GINJ, small=True)
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    xe = np.linspace(0, h["Et"].max() * 1.05, 40)
                    plot(C.xy({"History": (h["Et"], h["F"]), f"N = {h['N_used']:,.0f} MMSTB": (xe, h["N_used"] * xe)},
                              "Havlena-Odeh: F vs Et", "Et = Eo + m·Eg + Efw (rb/stb)", "F (MMrb)", modes={"History": "markers"},
                              colors={"History": C.OIL, f"N = {h['N_used']:,.0f} MMSTB": C.P50C}, dashes={f"N = {h['N_used']:,.0f} MMSTB": "dash"}), "mb_ho")
                with b.container(border=True):
                    plot(C.xy({"F / Et": (h["np"], h["campbell"])}, "Campbell plot", "Np (MMstb)", "F / Et (MMSTB)", modes={"F / Et": "lines+markers"},
                              colors={"F / Et": C.WATER}, hlines=[(h["N_used"], "N", C.MUTED)]), "mb_camp")
                a, b = st.columns(2, gap="medium")
                with a.container(border=True):
                    tcol = hist["Time"].to_numpy(float) if "Time" in hist.columns else np.arange(len(hist))
                    plot(C.stacked_area(tcol, {kk: v for kk, v in h["drive"].items() if np.nanmax(v) > 0.005}, "Drive indices",
                                        "share of withdrawal", "Time (years)",
                                        colors={"Depletion (oil + gas expansion)": C.OIL, "Gas cap": C.GAS, "Rock & water compressibility": C.P10C,
                                                "Water influx (net)": C.WATER, "Injection": C.GINJ}), "mb_drive")
                with b.container(border=True):
                    S1 = 1
                    npm = h["np"][None, :]
                    fwd = E.MB.forward_oil(np.array([h["N_used"]]), npm, hist.get("Wp", 0 * hist["Np"]).to_numpy(float)[None, :],
                                           hist.get("Wi", 0 * hist["Np"]).to_numpy(float)[None, :],
                                           hist.get("Gi", 0 * hist["Np"]).to_numpy(float)[None, :] * 1000.0, np.array([pi_mb]), lk_mb, rp_,
                                           m=m_mb, cf=CFG["pvt_cf"], cw=CFG["pvt_cw"])
                    plot(C.xy({"Measured": (tcol, h["p"]), "MB model (no aquifer)": (tcol, fwd["pressure"][0])}, "Pressure history match",
                              "Time (years)", "psia", modes={"Measured": "markers"}, colors={"Measured": C.P90C, "MB model (no aquifer)": C.P50C}), "mb_hm")
                with st.expander("Material balance terms"):
                    st.dataframe(pd.DataFrame({"Time": tcol, "Pressure": h["p"], "Np": h["np"], "Bo": h["bo"], "Rs": h["rs"], "Bg": h["bg"],
                                               "F (MMrb)": h["F"], "Eo": h["Eo"], "Eg": h["Eg"], "Efw": h["Efw"], "Et": h["Et"],
                                               "F/Et": h["campbell"]}).style.format(precision=4), hide_index=True, width="stretch")
            except (KeyError, ValueError) as exc:
                st.error(f"Could not run material balance – check the columns: {exc}")
        # history match + hand-over to the forecast
        if hist is not None and len(hist) >= 3 and "Pressure" in hist.columns:
            with st.container(border=True):
                ui.section("🎯", "History match", "Fit the in-place volume so the material balance reproduces the measured pressure")
                h1, h2, h3, h4 = st.columns([1.1, 1.1, 1.1, 1])
                guess = float(np.mean(CFG["ogiip_range" if IS_GAS else "stoiip_range"]))
                rng_mult = h1.select_slider("Search range (× input mid)", [2, 3, 5, 10, 20], value=5, key="wx_mb_rng",
                                            help="The volume is searched between mid / x and mid × x.")
                aq_fix = h2.number_input("Aquifer support (share of voidage)", 0.0, 0.9, 0.0, 0.01, key="wx_mb_aq",
                                         help="Held fixed unless 'Also fit aquifer' is ticked.")
                fit_aq = h3.checkbox("Also fit aquifer", value=False, key="wx_mb_fitaq",
                                     help="Volume and aquifer trade off in a tank model: many pairs give the same pressure. "
                                          "Fit both only with a long history or an independent volume estimate.")
                fit_m = (not IS_GAS) and h3.checkbox("Also fit gas cap m", value=False, key="wx_mb_fitm")
                if h4.button("🎯 Match", type="primary", width="stretch", key="wx_mb_match"):
                    hh = hist.sort_values("Time") if "Time" in hist.columns else hist
                    with st.spinner("Matching…"):
                        if IS_GAS:
                            r_ = E.MB.match_gas(hh, lk_mb, pi_mb, (guess / rng_mult, guess * rng_mult), fit_aq=fit_aq)
                            if not fit_aq:
                                # fixed aquifer: rerun the volume-only grid with that support
                                gg = np.geomspace(guess / rng_mult, guess * rng_mult, 400)
                                P_ = E.MB.forward_gas(gg, np.tile(hh["Gp"].to_numpy(float), (len(gg), 1)), np.full(len(gg), pi_mb),
                                                      lk_mb, np.full(len(gg), aq_fix))
                                e_ = np.sqrt(np.mean((P_ - hh["Pressure"].to_numpy(float)[None, :]) ** 2, axis=1))
                                j_ = int(np.argmin(e_))
                                r_ = dict(N=float(gg[j_]), aq=aq_fix, m=0.0, rmse=float(e_[j_]), p_fit=P_[j_], p_obs=hh["Pressure"].to_numpy(float))
                        else:
                            rp_ = RP.params_from_cfg(CFG)
                            if fit_aq:
                                r_ = E.MB.match_oil(hh, lk_mb, pi_mb, rp_, m=m_mb, cf=CFG["pvt_cf"], cw=CFG["pvt_cw"],
                                                    n_bounds=(guess / rng_mult, guess * rng_mult), fit_aq=True, fit_m=fit_m)
                            else:
                                r_ = E.MB.match_oil(hh, lk_mb, pi_mb, rp_, m=m_mb, cf=CFG["pvt_cf"], cw=CFG["pvt_cw"],
                                                    n_bounds=(guess / rng_mult, guess * rng_mult), fit_aq=False, fit_m=fit_m,
                                                    aq_max=0.0)
                                if aq_fix > 0:   # rerun the grid with the fixed aquifer support
                                    nn = np.geomspace(guess / rng_mult, guess * rng_mult, 300)
                                    k_ = len(nn)
                                    tile = lambda c: np.tile(E.MB._col(hh, c, hh["Pressure"].to_numpy(float)), (k_, 1))
                                    out_ = E.MB.forward_oil(nn, tile("Np"), tile("Wp"), tile("Wi"), tile("Gi") * 1000.0, np.full(k_, pi_mb),
                                                            lk_mb, rp_, aq=np.full(k_, aq_fix), m=r_["m"], cf=CFG["pvt_cf"], cw=CFG["pvt_cw"])
                                    e_ = np.sqrt(np.mean((out_["pressure"] - hh["Pressure"].to_numpy(float)[None, :]) ** 2, axis=1))
                                    j_ = int(np.argmin(e_))
                                    r_.update(N=float(nn[j_]), aq=aq_fix, rmse=float(e_[j_]), p_fit=out_["pressure"][j_])
                        r_["t"] = hh["Time"].to_numpy(float) if "Time" in hh.columns else np.arange(len(hh), dtype=float)
                        r_["pi"], r_["gas"], r_["guess"], r_["range"] = float(pi_mb), IS_GAS, guess, rng_mult
                        ss.mb_match = r_
                mm = ss.get("mb_match")
                if mm and mm.get("gas") == IS_GAS:
                    unit_ = "Bcf" if IS_GAS else "MMSTB"
                    edge = mm["N"] <= mm["guess"] / mm["range"] * 1.02 or mm["N"] >= mm["guess"] * mm["range"] * 0.98
                    k = st.columns(4)
                    ui.kpi(k[0], "Matched " + ("OGIIP" if IS_GAS else "STOIIP"), fmt(mm["N"]), unit_, "", C.OIL if not IS_GAS else C.GAS, small=True)
                    ui.kpi(k[1], "Aquifer support", f"{mm['aq']:.0%}", "", "of voidage", C.WATER, small=True)
                    ui.kpi(k[2], "Gas-cap ratio m", f"{mm['m']:.2f}", "", "", C.GINJ, small=True)
                    ui.kpi(k[3], "Pressure RMSE", f"{mm['rmse']:,.1f}", "psi", f"{mm['rmse'] / max(np.mean(mm['p_obs']), 1) * 100:.2f}% of mean", C.P10C, small=True)
                    if edge:
                        st.warning("The match sits at the edge of the search range – widen the range and match again.")
                    plot(C.xy({"Measured": (mm["t"], mm["p_obs"]), "Matched model": (mm["t"], mm["p_fit"])}, "Matched pressure",
                              "Time (years)", "psia", modes={"Measured": "markers"}, colors={"Measured": C.P90C, "Matched model": C.P50C},
                              height=340), "mb_match_plot")
                    u1, u2 = st.columns([1.2, 1])
                    unc = u1.slider("Uncertainty to carry into the forecast (± %)", 0, 50, 10, 1, key="wx_mb_unc")
                    u1.caption(f"Forecast will use {'OGIIP' if IS_GAS else 'STOIIP'} {mm['N'] * (1 - unc / 100):,.0f} – {mm['N'] * (1 + unc / 100):,.0f} {unit_}, "
                               f"Pi {mm['pi']:,.0f} psia ±2 %, aquifer {mm['aq']:.0%} ± 5 pts"
                               + ("" if IS_GAS else f", gas cap m {mm['m']:.2f}") + ", and switches on PVT + RelPerm coupling.")
                    if u2.button("✅ Use this material balance", type="primary", width="stretch", key="wx_mb_use"):
                        new = {("ogiip_range" if IS_GAS else "stoiip_range"): (round(mm["N"] * (1 - unc / 100), 1), round(mm["N"] * (1 + unc / 100), 1)),
                               "initial_pressure_range": (round(mm["pi"] * 0.98), round(mm["pi"] * 1.02)),
                               "cp_aq_range": (round(max(mm["aq"] - 0.05, 0.0), 3), round(min(mm["aq"] + 0.05, 0.9), 3)),
                               "couple_pvt": True}
                        if not IS_GAS:
                            new["cp_gascap_m"] = round(mm["m"], 3)
                        if IS_WI:
                            new["aquifer_strength_range"] = new["cp_aq_range"]
                        for k_, v_ in new.items():
                            CFG[k_] = v_
                            for kk in list(ss.keys()):
                                if str(kk).startswith(("ws_", "wn_", "wr_", "wc_", "we_")) and k_ in str(kk):
                                    del ss[kk]
                        ss.mb_applied = True
                        st.rerun()
                    if ss.pop("mb_applied", False):
                        st.success("Copied to ⚙️ Setup (volumes, pressure, aquifer, coupling). Press ▶ Run simulation to forecast with it.")
        # forecast pressure
        if RES is not None:
            with st.container(border=True):
                ui.section("🔮", "Forecast pressure by material balance", "P90 / P50 / P10 representative scenarios of the last run")
                idxs = [RES["p_index"][q_] for q_ in ("P90", "P50", "P10")]
                if RC.get("couple_pvt"):
                    pser = {lab: RES["pressure"][i_] for lab, i_ in zip(("P90", "P50", "P10"), idxs)}
                    st.caption("The run is PVT-coupled, so these are the pressures the prediction used.")
                elif IS_GAS:
                    pr_f = E.MB.forward_gas(RES["stoiip"][idxs], RES["cum"][idxs], np.array([RES["scenarios"][i_]["initial_pressure"] for i_ in idxs]), lk_mb)
                    pser = dict(zip(("P90", "P50", "P10"), pr_f))
                else:
                    cw_ = np.cumsum(RES["wp_total"][idxs] * dt, axis=1) / 1000
                    ci_ = np.cumsum(RES["wi_total"][idxs] * dt, axis=1) / 1000
                    cg_ = np.cumsum(RES["gi_total"][idxs] * dt, axis=1)
                    aq_ = np.array([RES["runs"][i_]["extras"].get("aquifer_support", 0.0) for i_ in idxs])
                    fw_ = E.MB.forward_oil(RES["stoiip"][idxs], RES["cum"][idxs], cw_, ci_, cg_,
                                           np.array([RES["scenarios"][i_]["initial_pressure"] for i_ in idxs]), lk_mb,
                                           RP.params_from_cfg(CFG), aq=aq_, m=float(CFG.get("cp_gascap_m", 0.0)), cf=CFG["pvt_cf"], cw=CFG["pvt_cw"])
                    pser = dict(zip(("P90", "P50", "P10"), fw_["pressure"]))
                    st.caption("Uses the 🧪 PVT tab with the simulated oil, water and injection volumes (the run itself used the simple tank).")
                plot(C.lines(t, start_dt, pser, "Reservoir pressure – material balance", "psia",
                             colors={"P90": C.P90C, "P50": C.P50C, "P10": C.P10C}), "mb_fc")

with TABS["📖 Guide"]:
    from hyperion import guide as G
    G.render()


# =============================================================================
# Hero + status (last, so they reflect every input of this run)
# =============================================================================
_h = cfg_hash(CFG)
if ss.results is None:
    badge = ("● Not run yet", "idle")
elif ss.results_hash == _h and RES is not None:
    badge = (f"● Up to date · {len(RES['runs']):,} runs · {RES['runtime_s']:.1f}s", "ok")
else:
    badge = ("● Inputs changed – press Run", "warn")
with HERO.container():
    ui.hero("Hyperion Forecasting Studio",
            f"{ss.project_name} · {FIELD_ICONS[FT]} {FT} · {CFG['project_start_date']} → {CFG['project_end_date']}",
            [badge, (f"{int(CFG['simulation_number']):,} Monte Carlo runs", ""),
             (f"Seed {CFG['random_seed']}" if CFG["random_seed"] else "Random seed", "")]
            + ([(f"💧 {CFG['wi_scheme']}", "")] if IS_WI and str(CFG["wi_model"]).startswith("Pattern") and not RES_LEVEL else [])
            + ([("🏔️ Reservoir level", "")] if RES_LEVEL else [])
            + ([("🧪 PVT + RelPerm coupled", "")] if CFG.get("couple_pvt") else []))
status_box.markdown(f"<div class='status'><span class='badge {badge[1]}'>{badge[0]}</span></div>", unsafe_allow_html=True)
