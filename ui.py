"""Styling + small HTML components for Hyperion v5.1 (light default, dark optional)."""
import streamlit as st

BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap');
html, body, .stApp, .stMarkdown, p, label, input, textarea, button, h1, h2, h3, h4 { font-family: 'Inter', system-ui, sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded, span[class*="material"] { font-family: 'Material Symbols Rounded' !important; }
header[data-testid="stHeader"] { background: transparent; pointer-events: none; }
header[data-testid="stHeader"] * { pointer-events: none; }
header[data-testid="stHeader"] button, header[data-testid="stHeader"] a { pointer-events: auto; }
.block-container { padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1500px; }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
h1, h2, h3, h4 { letter-spacing: -0.02em; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) { border-radius: 18px !important; }
.stTabs [data-baseweb="tab-list"] { gap: 2px; padding: 6px; border-radius: 14px; flex-wrap: wrap !important; overflow: visible !important; }
.stTabs [data-baseweb="tab"] { height: 38px; border-radius: 10px; padding: 0 10px; font-weight: 600; }
.stTabs [data-baseweb="tab"] p { font-size: 14px; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #06B6D4 0%, #8B5CF6 100%); border: 0; color: white;
  font-weight: 700; letter-spacing: 0.02em; border-radius: 12px; height: 48px; box-shadow: 0 8px 24px rgba(34,211,238,0.25); }
.stButton > button[kind="primary"]:hover { filter: brightness(1.08); }
.stButton > button, .stDownloadButton > button { border-radius: 10px; }
/* hero: fixed height so a changing status never moves the page */
.hero { padding: 20px 28px; border-radius: 22px; margin-bottom: 14px; position: relative; overflow: hidden; height: 148px; box-sizing: border-box; }
.hero:after { content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; }
.hero-title { font-size: 32px; font-weight: 800; letter-spacing: -0.03em; margin: 0; -webkit-background-clip: text; color: transparent; white-space: nowrap; }
.hero-sub { margin-top: 2px; font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.hero-badges { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; margin-right: 6px; margin-top: 10px; white-space: nowrap; }
.status { height: 30px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; margin-top: 4px; }
.status .badge { margin-top: 0; max-width: 100%; overflow: hidden; text-overflow: ellipsis; vertical-align: middle; }
.kpi { padding: 16px 18px; border-radius: 16px; min-height: 138px; margin-bottom: 8px; position: relative; overflow: hidden; }
.kpi:before { content: ""; position: absolute; left: 0; top: 0; height: 3px; width: 100%; background: var(--acc); }
.kpi-label { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; }
.kpi-value { font-size: 28px; font-weight: 800; margin-top: 6px; letter-spacing: -0.02em; }
.kpi-unit { font-size: 13px; font-weight: 600; margin-left: 6px; }
.kpi-sub { font-size: 12px; margin-top: 4px; }
.kpi.sm { min-height: 96px; padding: 12px 14px; }
.kpi.sm .kpi-value { font-size: 21px; }
.kpi.sm .kpi-label { font-size: 11px; }
.sec { display: flex; align-items: center; gap: 10px; margin: 8px 0 2px 0; }
.sec-ico { width: 30px; height: 30px; border-radius: 9px; display: flex; align-items: center; justify-content: center; font-size: 16px; }
.sec-t { font-size: 15px; font-weight: 700; }
.sec-s { font-size: 12px; }
.ins { padding: 10px 12px; border-radius: 12px; margin-bottom: 8px; border-left: 3px solid var(--c); font-size: 13.5px; }
.brand { font-size: 22px; font-weight: 800; letter-spacing: 0.18em; -webkit-background-clip: text; color: transparent; }
.brand-sub { font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; margin-top: -4px; }
.empty { text-align: center; padding: 60px 20px; }
.empty .big { font-size: 56px; }
.chip { display:inline-block; padding: 3px 9px; border-radius: 8px; font-size: 12px; margin: 2px 4px 2px 0; font-family: 'JetBrains Mono', monospace; }
[data-testid="stMetricValue"] { font-weight: 800; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
.guide h3 { margin-top: 0.6rem; }
.eq { font-family: 'JetBrains Mono', monospace; font-size: 13px; padding: 8px 12px; border-radius: 10px; margin: 6px 0; overflow-x: auto; }
</style>
"""

LIGHT_CSS = """
<style>
.stApp { background:
    radial-gradient(1100px 520px at 8% -12%, rgba(34,211,238,0.10), transparent 60%),
    radial-gradient(900px 480px at 100% -5%, rgba(167,139,250,0.10), transparent 60%), #FFFFFF; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%); border-right: 1px solid #E2E8F0; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {
  background: #FFFFFF; border: 1px solid #E2E8F0 !important; box-shadow: 0 6px 22px rgba(15,23,42,0.06); }
.stTabs [data-baseweb="tab-list"] { background: #F1F5F9; border: 1px solid #E2E8F0; }
.stTabs [data-baseweb="tab"] { color: #475569; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, rgba(6,182,212,0.16), rgba(139,92,246,0.16)) !important; color: #0F172A !important; }
.hero { background: linear-gradient(120deg, rgba(6,182,212,0.10), rgba(139,92,246,0.10) 55%, rgba(16,185,129,0.07)); border: 1px solid #E2E8F0; }
.hero:after { background: radial-gradient(circle, rgba(6,182,212,0.18), transparent 65%); }
.hero-title { background: linear-gradient(90deg, #0F172A, #0891B2 45%, #7C3AED); -webkit-background-clip: text; }
.hero-sub { color: #475569; }
.badge { border: 1px solid #CBD5E1; background: #FFFFFF; color: #334155; }
.badge.ok { color: #047857; border-color: rgba(5,150,105,0.45); background: #ECFDF5; }
.badge.warn { color: #B45309; border-color: rgba(217,119,6,0.45); background: #FFFBEB; }
.badge.idle { color: #64748B; }
.kpi { background: #FFFFFF; border: 1px solid #E2E8F0; box-shadow: 0 4px 16px rgba(15,23,42,0.05); }
.kpi-label, .kpi-unit, .kpi-sub { color: #64748B; }
.kpi-value { color: #0F172A; }
.kpi-sub b { color: #334155; }
.sec-ico { background: linear-gradient(135deg, rgba(6,182,212,0.16), rgba(139,92,246,0.16)); }
.sec-t { color: #0F172A; } .sec-s { color: #64748B; }
.ins { background: #F8FAFC; color: #1E293B; }
.brand { background: linear-gradient(90deg, #0891B2, #7C3AED); -webkit-background-clip: text; }
.brand-sub { color: #64748B; }
.empty { color: #64748B; }
.chip { background: rgba(8,145,178,0.08); color: #0E7490; border: 1px solid rgba(8,145,178,0.25); }
.eq { background: #F1F5F9; color: #0F172A; border: 1px solid #E2E8F0; }
</style>
"""

DARK_CSS = """
<style>
.stApp { background:
    radial-gradient(1100px 520px at 8% -12%, rgba(34,211,238,0.13), transparent 60%),
    radial-gradient(900px 480px at 100% -5%, rgba(167,139,250,0.12), transparent 60%),
    radial-gradient(800px 600px at 50% 120%, rgba(52,211,153,0.06), transparent 60%), #070B16; color: #E5E7EB; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B1222 0%, #070B16 100%); border-right: 1px solid rgba(148,163,184,0.12); }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {
  background: linear-gradient(180deg, rgba(17,24,39,0.72), rgba(15,23,42,0.55)); border: 1px solid rgba(148,163,184,0.14) !important;
  box-shadow: 0 10px 30px rgba(0,0,0,0.25), inset 0 1px 0 rgba(255,255,255,0.03); }
.stTabs [data-baseweb="tab-list"] { background: rgba(15,23,42,0.6); border: 1px solid rgba(148,163,184,0.12); }
.stTabs [data-baseweb="tab"] { color: #94A3B8; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, rgba(34,211,238,0.18), rgba(167,139,250,0.18)) !important; color: #F8FAFC !important; }
.hero { background: linear-gradient(120deg, rgba(34,211,238,0.12), rgba(139,92,246,0.12) 55%, rgba(52,211,153,0.08)); border: 1px solid rgba(148,163,184,0.16); }
.hero:after { background: radial-gradient(circle, rgba(34,211,238,0.25), transparent 65%); }
.hero-title { background: linear-gradient(90deg, #F8FAFC, #67E8F9 45%, #C4B5FD); -webkit-background-clip: text; }
.hero-sub { color: #94A3B8; }
.badge { border: 1px solid rgba(148,163,184,0.2); background: rgba(15,23,42,0.6); color: #CBD5E1; }
.badge.ok { color: #6EE7B7; border-color: rgba(52,211,153,0.4); }
.badge.warn { color: #FCD34D; border-color: rgba(251,191,36,0.4); }
.badge.idle { color: #94A3B8; }
.kpi { background: linear-gradient(180deg, rgba(17,24,39,0.85), rgba(15,23,42,0.65)); border: 1px solid rgba(148,163,184,0.14); }
.kpi-label, .kpi-unit, .kpi-sub { color: #94A3B8; }
.kpi-value { color: #F8FAFC; }
.kpi-sub b { color: #CBD5E1; }
.sec-ico { background: linear-gradient(135deg, rgba(34,211,238,0.22), rgba(139,92,246,0.22)); }
.sec-t { color: #F1F5F9; } .sec-s { color: #94A3B8; }
.ins { background: rgba(15,23,42,0.6); color: #E2E8F0; }
.brand { background: linear-gradient(90deg, #67E8F9, #C4B5FD); -webkit-background-clip: text; }
.brand-sub { color: #64748B; }
.empty { color: #94A3B8; }
.chip { background: rgba(34,211,238,0.10); color: #A5F3FC; border: 1px solid rgba(34,211,238,0.25); }
.eq { background: rgba(15,23,42,0.7); color: #E2E8F0; border: 1px solid rgba(148,163,184,0.18); }
</style>
"""

THEMES = {
    False: {"theme.base": "light", "theme.primaryColor": "#0891B2", "theme.backgroundColor": "#FFFFFF",
            "theme.secondaryBackgroundColor": "#F1F5F9", "theme.textColor": "#0F172A"},
    True: {"theme.base": "dark", "theme.primaryColor": "#22D3EE", "theme.backgroundColor": "#070B16",
           "theme.secondaryBackgroundColor": "#0F172A", "theme.textColor": "#E5E7EB"},
}


def apply_theme(dark):
    """Switch Streamlit's own widget theme (light default). Returns True when a rerun is needed."""
    from streamlit import config as _cfg
    want = THEMES[bool(dark)]
    if _cfg.get_option("theme.base") != want["theme.base"]:
        for k, v in want.items():
            _cfg.set_option(k, v)
        return True
    return False


def inject_css(dark=False):
    st.markdown(BASE_CSS + (DARK_CSS if dark else LIGHT_CSS), unsafe_allow_html=True)


def hero(title, subtitle, badges):
    b = "".join(f"<span class='badge {cls}'>{txt}</span>" for txt, cls in badges)
    st.markdown(f"<div class='hero'><div class='hero-title'>{title}</div><div class='hero-sub'>{subtitle}</div>"
                f"<div class='hero-badges'>{b}</div></div>", unsafe_allow_html=True)


def kpi(col, label, value, unit="", sub="", accent="#22D3EE", small=False):
    col.markdown(
        f"<div class='kpi{' sm' if small else ''}' style='--acc:{accent}'><div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}<span class='kpi-unit'>{unit}</span></div>"
        f"<div class='kpi-sub'>{sub}</div></div>", unsafe_allow_html=True)


def section(icon, title, subtitle=""):
    st.markdown(f"<div class='sec'><div class='sec-ico'>{icon}</div><div><div class='sec-t'>{title}</div>"
                f"<div class='sec-s'>{subtitle}</div></div></div>", unsafe_allow_html=True)


def insight(text, color="#22D3EE"):
    st.markdown(f"<div class='ins' style='--c:{color}'>{text}</div>", unsafe_allow_html=True)


def chips(items):
    st.markdown("".join(f"<span class='chip'>{x}</span>" for x in items), unsafe_allow_html=True)


def empty_state(icon, title, text):
    st.markdown(f"<div class='empty'><div class='big'>{icon}</div><h3>{title}</h3><p>{text}</p></div>",
                unsafe_allow_html=True)
