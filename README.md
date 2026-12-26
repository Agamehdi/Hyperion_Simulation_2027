# Hyperion v5.2 · Forecasting Studio

Probabilistic (Monte Carlo) production forecasting for oil, gas and waterflood / gas-injection projects,
with PVT, relative permeability and material balance built in. v3, v4, v5 and v5.1 project files still open. v5.2 adds MB history match, multiple reservoirs, 13 distributions and a reset button.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
Run the command **from this folder**, so `.streamlit/config.toml` (white theme) is picked up.
Dark mode: sidebar → 🎨 Appearance.

## Structure
```
app.py                 UI (Streamlit)
hyperion/engine.py     simulation engine (Arps, reservoir-level plateau, slots, waterflood, VRR, coupling, economics)
hyperion/pvt.py        black-oil + gas + water PVT correlations
hyperion/relperm.py    Corey / LET relative permeability, fractional flow, Buckley-Leverett, layered water cut
hyperion/mbal.py       Havlena-Odeh, p/Z, drive indices, forward material balance (pressure + GOR)
hyperion/charts.py     Plotly chart kit (classic realization profiles, fans, x-y, Gantt, waterfall …)
hyperion/ui.py         light / dark theme, CSS, KPI cards
hyperion/guide.py      in-app user guide
.streamlit/config.toml white theme
```

## Tabs
| Tab | Contents |
|---|---|
| ⚙️ Setup | Forecast level (well / reservoir), inputs in cards, waterflood scheme, modules incl. PVT + RelPerm coupling |
| 📊 Overview | KPI cards, total production profile, exceedance curve, insights |
| 🛢️ Production | Rate, incremental, cumulative, RF, pressure, injection, annual and year-end tables |
| 🏗️ Wells | P90/P50/P10 scenario: stacked wells, Gantt, well table, histograms |
| 💧 Injection & VRR | VRR (water + gas, instantaneous + cumulative), injection vs voidage, sweep, breakthrough, scheme shoot-out |
| 🌊 Fluids | Water cut / GOR / water and gas rates (physics ensembles or type-curve CSV), CGR / WGR |
| 🧪 PVT | Standing, Vasquez-Beggs, Glasø, Al-Marhoun, Petrosky-Farshad; Z by Hall-Yarborough, DAK, Papay; μ, Bw … |
| 📈 Rel Perm | Corey / LET water-oil and gas-oil, fractional flow, Welge tangent, BL profiles, layered water cut |
| ⚖️ Material Balance | Havlena-Odeh F–Et, Campbell, drive indices, p/Z, pressure history match, forecast pressure |
| 🎲 Uncertainty | Exceedance curves, histograms, representative scenarios, tornado |
| 💰 Economics | NPV distribution, P(NPV>0), IRR, payback, cash flow, value bridge, yearly table |
| 📤 Export | CSV files, well-by-well results, ZIP, project JSON |
| 📖 Guide | Workflow, equations, file formats, assumptions |
