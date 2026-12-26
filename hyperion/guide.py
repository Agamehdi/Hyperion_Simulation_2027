"""In-app user guide for Hyperion v5.1."""
import streamlit as st

from . import ui


def _eq(latex):
    st.latex(latex)


def render():
    ui.section("📖", "Hyperion user guide", "How the studio works, step by step – with the equations behind every module")
    st.write("")
    c1, c2 = st.columns([1, 1.6], gap="medium")
    with c1.container(border=True):
        st.markdown("""
#### 🚀 Quick start
1. **Sidebar** – name the project and pick the **field type** (Oil, Gas, Oil + WI, Oil + WI & GI).
2. **⚙️ Setup** – choose **Well level** or **Reservoir level**, then set dates, volumes, wells, decline (or plateau) and injection.
3. *(optional)* **🧪 PVT** and **📈 Rel Perm** – pick the fluid preset and correlations, check the curves.
   Switch on **Setup → Modules → Use PVT & RelPerm in the prediction** to let them drive water cut, GOR and pressure.
4. Press **▶ Run simulation**. **↺ Reset parameters** (under the Run button) puts every input back to its default. The badge under the button turns green when results match the inputs.
5. Read **📊 Overview**, then dig into **🛢️ Production**, **🏗️ Wells**, **💧 Injection & VRR**, **🌊 Fluids**, **🎲 Uncertainty** and **💰 Economics**.
6. **⚖️ Material Balance** checks the in-place volume against pressure history and forecasts pressure.
7. **📤 Export** – CSV tables, everything as .zip, and the project file (.json) to reopen later.

#### 🎨 Appearance
*Sidebar → Appearance*: white background by default, **Dark mode** toggle, profile chart style
(**Classic** = every realization + P90/P50/P10 lines with peak labels; **Modern** = shaded P90–P10 band) and time axis
(years from start or calendar dates).

#### 📏 Conventions
* **P90** = low case (90 % chance to exceed) = 10th percentile; **P10** = high case.
* Rates: oil Mstb/d, gas MMscf/d, water Mstb/d. Volumes: MMSTB, Bcf, MMbbl.
* Economics: MM$, yearly cash flow, index 0 = up-front CAPEX.
* Inputs marked with a range are sampled per scenario. *Setup → Monte Carlo → Probability distributions* offers Uniform,
  Triangular (mid / low / high mode), Normal, Lognormal, PERT (mid / low / high mode), Log-uniform, Beta(2,2),
  Discrete L/M/H and Fixed, with a shape preview.
* Project dates can run from 1950 to 2100.
""")
    with c2.container(border=True):
        st.markdown("#### 🧭 What each tab does")
        rows = [
            ("⚙️ Setup", "All simulation inputs. Economics, tornado and fluids update live after a run; everything else needs ▶ Run."),
            ("📊 Overview", "KPIs, total production profile, exceedance curve, cumulative, automatic insights."),
            ("🛢️ Production", "Rate, incremental, cumulative, recovery factor, pressure, annual tables (annualised and year-end)."),
            ("🏗️ Wells", "P90 / P50 / P10 scenario: stacked well rates, Gantt schedule, well table, EUR per well."),
            ("💧 Injection & VRR", "VRR (water + gas), injection vs voidage, sweep, breakthrough, scheme shoot-out."),
            ("🌊 Fluids", "Water cut, GOR, water and gas rates – from type-curve CSVs or from PVT + RelPerm physics."),
            ("🧪 PVT", "Black-oil and gas correlations with overlay plots of every correlation and a downloadable table."),
            ("📈 Rel Perm", "Corey / LET curves, fractional flow, Welge tangent, Buckley-Leverett profiles, layered water cut."),
            ("⚖️ Material Balance", "Havlena-Odeh, Campbell plot, drive indices, p/Z for gas, forecast pressure."),
            ("🎲 Uncertainty", "Distributions, exceedance, representative scenarios, tornado (fast OAT proxy)."),
            ("💰 Economics", "NPV / IRR / payback per scenario, cash-flow profile, value bridge, case summary."),
        ]
        for name, txt in rows:
            st.markdown(f"**{name}** – {txt}")

    st.write("")
    with st.expander("🛢️ Well level vs 🏔️ Reservoir level", expanded=True):
        st.markdown("""
**Well level** – each producer has an Arps decline. The field is the sum of the wells after slot limits
(Option A: drop the oldest well · Option B: keep the highest-rate wells), facility cap, uptime, economic limit and
the recoverable-volume cap.""")
        _eq(r"q(t)=\frac{q_i}{\left(1+b\,D_i\,t\right)^{1/b}}\qquad (b=0:\ q=q_i e^{-D_i t})")
        st.markdown("""
**Reservoir level** – one field profile per scenario: linear **ramp-up**, **plateau** until a chosen share of the EUR has been
produced, then an Arps **decline** whose initial decline is sized so the remaining volume integrates to the EUR:""")
        _eq(r"EUR = RF\times \text{in-place},\qquad D_i=\frac{q_{plateau}}{(1-b)\,(EUR-N_{p,plateau})}")
        st.markdown("Wells still define timing (Gantt) and cost (economics). Use it for screening, concept selection and "
                    "when well-by-well data are not available yet.")
        st.markdown("""**Multiple reservoirs** – tick *Multiple reservoirs* and fill one row per reservoir (e.g. Nahr Umr, Main Pay):
in-place, plateau, RF ranges, ramp-up, plateau end, decline b and start year. *Run* = **All active together** (all reservoirs
share the facility limit – when the sum is above it every reservoir is cut back pro rata) or **Only <name>** (standalone).
🛢️ Production then shows each reservoir's P90/P50/P10 and a stacked P50 by reservoir.""")

    with st.expander("💧 Water injection models"):
        st.markdown("""
**Pattern-based (physics-informed)** – scheme presets (peripheral, down-dip, direct / staggered line, 5-spot, inverted 7- and 9-spot,
dispersed, custom) set the producers-per-injector ratio, areal-sweep factor, response lag and aquifer interaction.""")
        _eq(r"M=\frac{k_{rw}/\mu_w}{k_{ro}/\mu_o},\qquad E_{A,bt}=0.546+\frac{0.0317}{M}+\frac{0.302}{e^{M}}-0.0051\,M")
        _eq(r"E_A = E_{A,bt}+0.633\,\log_{10}\!\left(\frac{W_i}{W_{i,bt}}\right)")
        st.markdown("Injector response builds up as 1 − exp(−(t − start − lag)/τ). **VRR control** limits water injection to "
                    "(target − aquifer) × voidage, minus the reservoir volume of injected gas. **Legacy** = v3 uplift formula.")

    with st.expander("⚖️ Voidage replacement ratio (VRR)"):
        _eq(r"VRR=\frac{W_i B_w + G_i B_g}{N_p B_o + W_p B_w + (G_p - N_p R_s) B_g}")
        st.markdown("Shown both instantaneous (per time step) and cumulative. VRR ≈ 1 keeps pressure; < 0.8 the reservoir depletes; "
                    "> 1.3 risks fracturing and cycling. With PVT coupling Bo, Bw, Bg and Rs follow the forecast pressure and free "
                    "gas is included; without it Bo and Bw come from the waterflood inputs.")

    with st.expander("🧪 PVT correlations"):
        st.markdown("""
| Property | Correlations |
|---|---|
| Pb, Rs, Bo | Standing · Vasquez-Beggs · Glasø · Al-Marhoun · Petrosky-Farshad |
| Undersaturated Bo, co | Vasquez-Beggs (integrated compressibility) |
| Dead-oil μ | Beggs-Robinson · Glasø · Kartoatmodjo |
| Live / undersaturated μ | Beggs-Robinson · Vasquez-Beggs |
| Pseudo-criticals | Sutton (natural gas) · Standing (condensate) · Wichert-Aziz CO₂/H₂S correction |
| Z-factor | Hall-Yarborough · Dranchuk-Abou-Kassem · Papay |
| μg | Lee-Gonzalez-Eakin |
| Bw, μw | McCain |

Every plot overlays all correlations; the thick line is the active one (used in the prediction). Black-oil correlations
are less reliable for volatile oils and condensates – calibrate to lab PVT where you have it.""")
        _eq(r"B_g=0.005035\,\frac{Z\,T}{p}\ \ [\text{rb/scf}],\qquad B_t=B_o+(R_{si}-R_s)\,B_g")

    with st.expander("📈 Relative permeability & Buckley-Leverett"):
        _eq(r"\text{Corey: } k_{rw}=k_{rw}^{max}S_{wn}^{n_w},\ k_{ro}=k_{ro}^{max}(1-S_{wn})^{n_o},\quad S_{wn}=\frac{S_w-S_{wc}}{1-S_{wc}-S_{orw}}")
        _eq(r"\text{LET: } k_r=k_r^{max}\frac{S^L}{S^L+E\,(1-S)^T}")
        _eq(r"f_w=\frac{1}{1+\dfrac{k_{ro}\,\mu_w}{k_{rw}\,\mu_o}},\qquad \bar S_{w,bt}=S_{wc}+\frac{1}{\left.\frac{df_w}{dS_w}\right|_{S_{wf}}}")
        st.markdown("The **Welge tangent** from (Swc, 0) gives the front saturation. A **Dykstra-Parsons** layered model "
                    "(V = 0 homogeneous) splits the volume into layers of different permeability; high-k layers break through first, "
                    "so water cut rises gradually.")

    with st.expander("🔗 How PVT & RelPerm drive the prediction (coupling)"):
        st.markdown("""
When **Setup → Modules → Use PVT & RelPerm in the prediction** is on (needs a re-run):
* **Water cut** – recovery inside the water-contacted volume (share of STOIIP, sampled) is mapped to water cut with the layered
  Buckley-Leverett curve. Water rate = oil rate × fw / (1 − fw).
* **Pressure** – forward material balance each time step (Havlena-Odeh terms, bisection on pressure) with aquifer support,
  gas cap, rock and water compressibility, water and gas injection.
* **GOR** – Rs above Pb; below Pb, Tarner-type: free-gas saturation from the oil balance, then""")
        _eq(r"R = R_s + \frac{k_{rg}}{k_{ro}}\,\frac{\mu_o B_o}{\mu_g B_g},\qquad S_o=(1-S_{wc})\Big(1-\frac{N_p}{N}\Big)\frac{B_o}{B_{oi}}")
        st.markdown("""* **Waterflood physics** – mobility ratio from kr end-points and PVT viscosities; Bo, Bw from PVT.
* **Gas fields** – pressure from p/Z with the chosen Z correlation.
Every Monte Carlo run gets its own curve, so water cut, GOR and pressure come out as P90 / P50 / P10 ensembles.""")

    with st.expander("⚖️ Material balance"):
        _eq(r"F=N_p\left[B_o+(R_p-R_s)B_g\right]+W_pB_w-W_iB_w-G_iB_g = N\,(E_o+m\,E_g+E_{fw})+W_e")
        _eq(r"E_o=(B_o-B_{oi})+(R_{si}-R_s)B_g,\quad E_g=B_{oi}\Big(\frac{B_g}{B_{gi}}-1\Big),\quad E_{fw}=B_{oi}\frac{c_wS_{wc}+c_f}{1-S_{wc}}\Delta p")
        st.markdown("""* **F vs Et** through the origin gives STOIIP N. **Campbell plot** (F/Et vs Np): flat = volumetric,
rising = aquifer or unaccounted energy.
* **Drive indices** split the withdrawal into depletion, gas cap, compressibility, water influx and injection.
* **Gas**: p/Z = (pi/Zi)(1 − Gp/G) – the straight line hits p/Z = 0 at G.
* History CSV columns: `Time, Pressure, Np, Gp, Wp, Wi, Gi` (Np, Wp, Wi in MMstb; Gp, Gi in Bscf).
* **🎯 Match** searches the in-place volume (optionally aquifer support and gas cap) that minimises the pressure RMSE of the
  forward material balance. **✅ Use this material balance** copies the matched volume (± your uncertainty), Pi, aquifer and
  gas cap to ⚙️ Setup and switches on PVT + RelPerm coupling – press ▶ Run to forecast with it.
* Volume and aquifer trade off in a tank model (many pairs give the same pressure): fit both only with a long history.""")

    with st.expander("📄 File formats"):
        st.markdown("""
* **Oil type curve CSV**: `Normalized Cum Oil, MMstb`, `Water Cut, fr`, `GOR, scf/stb`
* **Gas type curve CSV**: `Normalized Cumulative Gas (Bcf)`, `CGR (bbl/MMscf)`, `WGR (bbl/MMscf)`
* **Material balance history CSV**: `Time, Pressure, Np, Gp, Wp, Wi, Gi`
* **Project file (.json)**: saved from the sidebar; v3, v4, v5 and v5.1 files all load.""")

    with st.expander("⚠️ Assumptions & limits"):
        st.markdown("""
* Oil rates follow Arps (well level) or the plateau model (reservoir level); PVT coupling changes water, gas and pressure,
  not the oil rate itself.
* Tank (zero-dimensional) pressure – no gradients, no well-bore hydraulics; pressure is capped at 1.2 × Pi.
* Black-oil correlations outside their data range (very heavy, volatile, sour fluids) can be off – check the overlay plots.
* The tornado is a fast one-at-a-time proxy, not a re-simulation.
* The dark-mode switch changes the theme of the running server, so with several users at once the last choice wins.""")
