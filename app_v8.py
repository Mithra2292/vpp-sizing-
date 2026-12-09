"""Streamlit app: VPP lifetime sizing (NSGA-II, NPV, EENS every year) with Excel and figure downloads.
Run: streamlit run app_v6.py"""
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
import vpp_backend_v5 as B
import vpp_export as X

st.set_page_config(page_title="Virtual power plant sizing tool", layout="wide")
st.title("Virtual power plant sizing tool")
st.caption("Solar PV + wind + micro-SMR + grid import, sized over a 25-year life. Upload hourly CSVs in the sidebar, run the optimization, then download the sizing and feasibility table and all plots from the last tab. Constant rupees, real discount rate.")

# ---------------- sidebar ----------------
sb = st.sidebar
sb.header("Data (hourly CSVs)")
f_s = sb.file_uploader("Solar: timestamp, ghi (W/m2)", type="csv")
f_w = sb.file_uploader("Wind: timestamp, wind_speed (m/s)", type="csv")
f_l = sb.file_uploader("Load: timestamp, load_kw", type="csv")
sb.header("Site")
z_ref = sb.number_input("Wind measurement height (m)", 1.0, 200.0, 50.0)
z_hub = sb.number_input("Hub height (m)", 1.0, 200.0, 50.0)
shear = sb.number_input("Shear exponent", 0.0, 0.6, 0.14)
sb.subheader("Wind turbine and grid tariff")
v_in = sb.number_input("Turbine cut-in speed (m/s)", 0.5, 6.0, 2.5, 0.1)
v_rated = sb.number_input("Turbine rated speed (m/s)", 5.0, 20.0, 11.0, 0.5)
v_out = sb.number_input("Turbine cut-out speed (m/s)", 15.0, 35.0, 25.0, 1.0)
tariff_x = sb.number_input("Grid tariff multiplier (x default Rs 5 / 7.5 / 10)", 0.1, 5.0, 1.0, 0.1)
use_h2 = sb.checkbox("Include hydrogen chain (needs fuel cell)", value=False)
sb.subheader("Maximum capacities")
ub = [sb.number_input("Max PV (kWp)", 0.0, 1e6, 3000.0),
      sb.number_input("Max wind (kW)", 0.0, 1e6, 1000.0),
      sb.number_input("Max SMR (kW)", 0.0, 1e6, 1000.0)]
if use_h2:
    ub += [sb.number_input("Max electrolyzer (kW)", 0.0, 1e6, 1500.0),
           sb.number_input("Max H2 tank (kWh-eq)", 0.0, 1e7, 20000.0),
           sb.number_input("Max fuel cell (kW)", 0.0, 1e6, 1000.0)]
else:
    ub += [0.0, 0.0, 0.0]
sb.subheader("Minimum capacities (optional)")
sb.caption("Leave at 0 to let the optimizer choose freely. Set a minimum to force a source into the design, e.g. so solar, wind and SMR are all present.")
lbv = [sb.number_input("Min PV (kWp)", 0.0, 1e6, 0.0), sb.number_input("Min wind (kW)", 0.0, 1e6, 0.0),
       sb.number_input("Min SMR (kW)", 0.0, 1e6, 0.0)]
lb = [min(l_, u_) for l_, u_ in zip(lbv, ub[:3])] + [0.0, 0.0, 0.0]
if any(l_ > u_ for l_, u_ in zip(lbv, ub[:3])):
    sb.warning("A minimum is above its maximum; the maximum is used.")
active = tuple(k for k, u in zip(B.TECHS, ub) if u > 0)
sb.header("Design selection")
rule = sb.radio("Pick the design from the Pareto front by", ["Compromise (closest to ideal point)", "Highest NPV"],
                help="Compromise scales NPV and worst-year EENS to 0-1 over the feasible designs and takes the one closest to (max NPV, min EENS).")
pick = lambda r_: B.select_compromise(r_) if rule.startswith("Compromise") else B.select_recommended(r_)
sb.header("Economics and reliability")
grid_cap = sb.number_input("Grid import cap (kW)", 0.0, 1e6, 1662.5)
r = sb.number_input("Real discount rate", 0.0, 0.5, 0.08, 0.005)
voll = sb.number_input("Value of lost load (Rs/kWh)", 0.0, 1000.0, 120.0)
smr_fuel = sb.number_input("SMR fuel + variable O&M (Rs/kWh of SMR energy)", 0.0, 50.0, 0.9, 0.05)
eens_t = sb.number_input("EENS target (kWh/yr)", 0.0, 1e9, 50000.0, 1000.0)
N = sb.number_input("Horizon N (years)", 5, 40, 25)
nu = sb.number_input("Replacement threshold nu", 0.0, 1.0, 0.5, 0.05)
with sb.expander("Scenarios (load growth, low-resource year)"):
    gl = st.number_input("Low load growth /yr", 0.0, 0.2, 0.02, 0.005)
    gb = st.number_input("Base load growth /yr", 0.0, 0.2, 0.03, 0.005)
    gh = st.number_input("High load growth /yr", 0.0, 0.2, 0.045, 0.005)
    pg_low = st.number_input("Probability low", 0.0, 1.0, 0.25, 0.05)
    pg_high = st.number_input("Probability high", 0.0, 1.0, 0.25, 0.05)
    pv_p10 = st.number_input("Low-resource PV factor", 0.5, 1.0, 0.96, 0.01)
    wt_p10 = st.number_input("Low-resource wind factor", 0.3, 1.0, 0.90, 0.01)
    st.caption("Factors are used only when the data has fewer than 3 full years; otherwise the P10 year is computed from the data.")
with sb.expander("Lifetime assumptions (placeholders)"):
    g_load = gb
    d_pv = st.number_input("PV degradation /yr", 0.0, 0.05, 0.005, 0.001, format="%.3f")
    d_wt = st.number_input("Wind degradation /yr", 0.0, 0.05, 0.003, 0.001, format="%.3f")
    d_el = st.number_input("Electrolyzer efficiency loss /yr", 0.0, 0.05, 0.008, 0.001, format="%.3f")
    d_fc = st.number_input("Fuel cell efficiency loss /yr", 0.0, 0.05, 0.008, 0.001, format="%.3f")
    e_pi = st.number_input("Tariff escalation /yr", -0.05, 0.2, 0.01, 0.005)
    e_f = st.number_input("Fuel escalation /yr", -0.05, 0.2, 0.005, 0.005)
    ec_el = st.number_input("Electrolyzer capex trend /yr", -0.2, 0.1, -0.04, 0.01)
    ec_fc = st.number_input("Fuel cell capex trend /yr", -0.2, 0.1, -0.03, 0.01)
with sb.expander("Technology table"):
    tdf = pd.DataFrame(B.DEFAULT_TECH).T
    tdf.index.name = "tech"
    tdf = st.data_editor(tdf, key="tech")
with sb.expander("Synthetic weather years (index method)"):
    use_syn = st.checkbox("Build synthetic years from baseline x index", value=True)
    n_syn = st.number_input("Synthetic years", 20, 300, 100, 10)
    blk = st.number_input("Block length (days)", 1, 15, 7)
    syn_seed = st.number_input("Weather seed", 0, 10**6, 1)
    scen_mode = st.selectbox("Low-resource factors from", ["auto", "assumed", "data"],
                             help="auto: from data if 3+ recorded years, else the assumed factors above. data: always from the synthetic years.")
with sb.expander("Stress days and optimizer"):
    K = st.number_input("Stress days K", 0, 15, 5)
    W = st.number_input("Stress window W (days)", 0, 10, 5)
    pop = st.number_input("Population", 10, 200, 30)
    gens = st.number_input("Generations", 3, 200, 25)
    seed = st.number_input("Seed", 0, 10**6, 0)
    nver = st.number_input("Designs to verify (8760 h)", 1, 15, 8)

tech = {k: dict(tdf.loc[k]) for k in B.TECHS}
for k in tech:
    tech[k]["life"] = int(tech[k]["life"])
p = B.Params(N=int(N), r=r, nu=nu, voll=voll, eens_target=eens_t, grid_cap_kw=grid_cap, g_load=g_load,
             g_cases=[(gl, pg_low), (gb, max(0.0, 1 - pg_low - pg_high)), (gh, pg_high)],
             pv_p10=pv_p10, wt_p10=wt_p10, active=active, smr_fuel=smr_fuel,
             d_pv=d_pv, d_wt=d_wt, d_el=d_el, d_fc=d_fc, e_tariff=e_pi, e_fuel=e_f,
             eps_capex=dict(PV=0, WT=0, SMR=0, EL=ec_el, TK=0, FC=ec_fc), z_ref=z_ref, z_hub=z_hub,
             shear=shear, tech=tech, v_in=v_in, v_rated=v_rated, v_out=v_out,
             tariff=B.default_tariff() * tariff_x)

settings = {"Wind measurement height (m)": z_ref, "Hub height (m)": z_hub, "Shear exponent": shear,
            "Turbine cut-in / rated / cut-out (m/s)": f"{v_in} / {v_rated} / {v_out}", "Grid tariff multiplier": tariff_x,
            "Hydrogen chain": use_h2, "Max PV / wind / SMR (kW)": f"{ub[0]} / {ub[1]} / {ub[2]}", "Min PV / wind / SMR (kW)": f"{lb[0]} / {lb[1]} / {lb[2]}",
            "Grid import cap (kW)": grid_cap, "Real discount rate": r, "VoLL (Rs/kWh)": voll,
            "SMR fuel + variable O&M (Rs/kWh)": smr_fuel, "EENS target (kWh/yr)": eens_t, "Horizon N (years)": int(N),
            "Replacement threshold nu": nu, "Load growth low / base / high": f"{gl} / {gb} / {gh}",
            "Probability low / base / high": f"{pg_low} / {max(0.0, 1 - pg_low - pg_high)} / {pg_high}",
            "Low-resource PV / wind factor": f"{pv_p10} / {wt_p10}", "PV / wind degradation per yr": f"{d_pv} / {d_wt}",
            "Tariff / fuel escalation per yr": f"{e_pi} / {e_f}", "Synthetic weather years": f"{use_syn}, n={n_syn}, block={blk}, seed={syn_seed}",
            "Low-resource factors from": scen_mode, "Stress days K / window W": f"{K} / {W}",
            "NSGA-II population / generations / seed": f"{pop} / {gens} / {seed}", "Designs to verify (8760 h)": nver}

# ---------------- data ----------------
try:
    if f_s and f_w and f_l:
        df, info = B.align_inputs(B.load_series(f_s, "ghi"), B.load_series(f_w, "wind_speed"),
                                  B.load_series(f_l, "load_kw"))
        st.success(f"Using your CSVs: {info['n_days']} days, {info['start']} to {info['end']}.")
    else:
        st.info("Upload the solar, wind and load CSVs in the sidebar to begin. Each file needs a timestamp column and one value column (ghi, wind_speed, load_kw), hourly.")
        st.stop()
except Exception as e:
    st.error(f"CSV problem: {e}")
    st.stop()

ref = (0.5 * ub[0], 0.5 * ub[1])
@st.cache_data(show_spinner="Building synthetic weather years and representative days...")
def get_bank(df, p_repr, _p, ref_pv, ref_wt, K, W, use_syn, n_syn, blk, syn_seed, scen_mode):
    pool = B.synth_pool(df, _p, int(n_syn), int(syn_seed), int(blk)) if use_syn else None
    return B.build_bank(df, _p, ref_pv, ref_wt, K=K, W=W, pool=pool, scen_mode=scen_mode)


bank = get_bank(df, repr(p), p, ref[0], ref[1], int(K), int(W), use_syn, int(n_syn), int(blk), int(syn_seed), scen_mode)
ctx = B.Ctx(bank, p)

sched = ctx.sched
if grid_cap > 1.0 * df.load_kw.max() * (1 + g_load) ** (int(N) - 1):
    st.info("The grid cap exceeds the peak load even after growth, so EENS is zero for every design and "
            "reliability will not limit the design. Lower the grid cap to test reliability.")

tabs = st.tabs(["Data & days", "Optimization", "Selected design", "Reliability by year",
                "Dispatch", "Verification (8760)", "Sensitivity", "Figures & downloads"])

with tabs[0]:
    st.subheader("Raw hourly data")
    st.line_chart(df[["load_kw"]].resample("D").mean())
    c1, c2, c3 = st.columns(3)
    c1.metric("Recorded days", bank.real_days)
    c2.metric("Days in pool", bank.n_days)
    c3.metric("Replacement / critical years", f"{sched['rep_times']} / {sched['T_crit']}")
    st.info("Low-resource scenario: " + bank.scen_source)
    if bank.syn_yr_pv is not None:
        h1 = go.Figure()
        h1.add_histogram(x=bank.syn_yr_pv / bank.syn_yr_pv.mean(), name="PV", opacity=0.6, nbinsx=25)
        h1.add_histogram(x=bank.syn_yr_wt / max(bank.syn_yr_wt.mean(), 1e-9), name="Wind", opacity=0.6, nbinsx=25)
        h1.update_layout(barmode="overlay", height=300, xaxis_title="Yearly yield / average year (synthetic years)",
                         yaxis_title="Years")
        st.plotly_chart(h1, width="stretch")
        if bank.syn_yr_pv.std() / max(bank.syn_yr_pv.mean(), 1e-9) < 0.01:
            st.caption("The synthetic years barely differ because the record is short; upload 3 or more years for real year-to-year variation.")
    st.write("Variability by month: value = baseline(month, day type, hour) x index. Std of the daily-mean index.")
    st.dataframe(B.index_summary(df, p), width="stretch")
    st.write("Typical days (24 groups, weights = days per year)")
    st.dataframe(bank.info_t, width="stretch")
    st.write("Stress days")
    st.dataframe(bank.info_s, width="stretch")
    if bank.info_w:
        st.write("Stress window", bank.info_w)
    st.caption(f"Weights sum to {bank.w_t.sum() + bank.w_s.sum() + (bank.info_w.get('days', 0) * bank.w_w.sum() if bank.w_w is not None else 0):.1f} days.")

with tabs[1]:
    st.write("Objectives: maximize NPV and minimize worst-year EENS, subject to EENS <= target in every critical year.")
    if st.button("Run NSGA-II", type="primary"):
        bar = st.progress(0.0)
        res = B.run_nsga2(ctx, lb, ub, int(pop), int(gens), int(seed),
                          progress_cb=lambda g, n: bar.progress(g / n))
        st.session_state["res"] = res
        st.session_state["ver"] = None
    res = st.session_state.get("res")
    if res:
        h = pd.DataFrame(res["history"]).set_index("gen")
        c1, c2 = st.columns(2)
        c1.write("Best feasible NPV (Rs)"); c1.line_chart(h["best_npv"])
        c2.write("Feasible designs in population"); c2.line_chart(h["n_feasible"])
        P = pd.DataFrame(res["X"], columns=B.TECHS)
        P["NPV_Rs"] = -res["F"][:, 0]; P["EENS_worst"] = res["F"][:, 1]; P["feasible"] = res["v"] <= 1e-12
        fig = go.Figure()
        for flag, nm, col in ((True, "Feasible", "#2a78d6"), (False, "Violates EENS target", "#b0b0ab")):
            q = P[P["feasible"] == flag]
            if len(q):
                fig.add_scatter(x=q["EENS_worst"], y=q["NPV_Rs"] / 1e7, mode="markers", name=nm, marker=dict(color=col, size=9))
        fig.update_layout(title="Pareto front", xaxis_title="Worst-year EENS (kWh)", yaxis_title="NPV (Rs crore)", height=350)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(P.round(1), width="stretch")
        st.write("Pareto front (as in the paper), downloadable")
        i_p, _ = pick(res)
        X._style()
        png, pdf = X._render(X.fig_pareto_paper(res, i_p, B.select_recommended(res)[0], eens_t))
        st.image(png, width=760)
        d1, d2, d3, _ = st.columns([1, 1, 1.4, 3])
        d1.download_button("Pareto PNG", png, "pareto_front.png", "image/png")
        d2.download_button("Pareto PDF", pdf, "pareto_front.pdf", "application/pdf")
        d3.download_button("Pareto designs (CSV)", P.round(3).to_csv(index=False), "pareto_designs.csv", "text/csv")
    else:
        st.info("Press Run NSGA-II.")

res = st.session_state.get("res")
if not res:
    for t in tabs[2:]:
        with t:
            st.info("Run the optimization first.")
    st.stop()

i, ok = pick(res)
x = res["X"][i]
rep = B.full_report(x, bank, p)
ib = rep["i_base"]
e = rep["econ"][ib]

with tabs[2]:
    if not ok:
        st.error("No design meets the EENS target. Showing the least-violating design.")
    st.dataframe(pd.DataFrame({"Capacity": x}, index=[B.TECH_LABELS[k] for k in B.TECHS]).loc[[B.TECH_LABELS[k] for k in active]].round(1))
    T1, T2 = X.sizing_feasibility(res, i, x, ctx, rep, p, int(nver), ok)
    st.write("Sizing and feasibility table")
    st.dataframe(T1.astype(str), width="stretch", hide_index=True)
    e1, e2, e3, _ = st.columns([1.3, 1.3, 1.6, 2])
    e1.download_button("Sizing table (Excel)", X.sizing_xlsx(T1, T2), "sizing_feasibility.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="sz_x")
    e2.download_button("Sizing table (CSV)", T1.to_csv(index=False), "sizing_feasibility.csv", "text/csv", key="sz_c")
    e3.download_button("All Pareto designs (CSV)", T2.to_csv(index=False), "pareto_feasibility.csv", "text/csv", key="sz_p")
    a, b, c, d = st.columns(4)
    a.metric("NPV (Rs crore)", f"{e['npv'] / 1e7:.2f}")
    b.metric("System LCOE (Rs/kWh)", f"{e['lcoe_sys']:.2f}")
    c.metric("Grid-only LCOE (Rs/kWh)", f"{e['lcoe_grid']:.2f}")
    d.metric("Payback (yr) / IRR", f"{e['payback']:.1f} / {e['irr'] * 100:.1f}%" if np.isfinite(e["payback"]) else
             f"none / {e['irr'] * 100:.1f}%" if np.isfinite(e["irr"]) else "none")
    st.write("Per-technology diagnostic LCOE (Rs/kWh)")
    if "lcoe_k" in e:
        st.dataframe(pd.Series(e["lcoe_k"], name="Rs/kWh").round(2).to_frame())
    yrs = np.arange(0, p.N + 1)
    f1 = go.Figure(); f1.add_bar(x=yrs, y=e["cf"] / 1e7, name="Cash flow")
    f1.add_scatter(x=yrs, y=e["cum_dcf"] / 1e7, name="Cumulative discounted")
    f1.update_layout(yaxis_title="Rs crore", xaxis_title="Year", height=350)
    st.plotly_chart(f1, width="stretch")
    cost = {**{k: v for k, v in e["pvcost"].items()}, "Fuel": e["pv_fuel"], "Grid energy": e["pv_grid"]}
    st.write("Discounted lifetime cost (Rs crore)")
    st.bar_chart(pd.Series(cost).div(1e7))

with tabs[3]:
    ser_all = rep["ser"]["unm"]
    yrs = np.arange(1, p.N + 1)
    f2 = go.Figure()
    for si in range(ser_all.shape[0]):
        f2.add_scatter(x=yrs, y=ser_all[si], name=ctx.combos[si]["name"], line=dict(width=3 if si == ib else 1))
    f2.add_hline(y=p.eens_target, line_dash="dash", annotation_text="target")
    for t in sched["T_crit"]:
        f2.add_vline(x=t, line_dash="dot")
    f2.update_layout(xaxis_title="Year", yaxis_title="kWh/yr", height=350)
    st.plotly_chart(f2, width="stretch")
    chk = B.check_all_years(x, bank, p)
    st.write("Worst of all 25 years = worst critical year:", chk["holds"])

with tabs[4]:
    yr = st.slider("Year", 1, p.N, 1)
    dd = B.day_dispatch(x, bank, p, yr)
    kind = st.selectbox("Block", list(dd.keys()))
    n = dd[kind]["L"].shape[0]
    k = st.slider("Day index", 0, n - 1, 0) if n > 1 else 0
    if kind == "win":
        st.caption("Stress window: 5 consecutive days shown as one 120-hour run (hour 0 to 119).")
    d_ = dd[kind]
    fig = go.Figure()
    for key in ("pv", "wt", "smr", "fc", "g", "u"):
        fig.add_bar(x=np.arange(d_["L"].shape[1]), y=d_[key][k], name=key)
    fig.add_scatter(x=np.arange(d_["L"].shape[1]), y=d_["L"][k], name="load", line=dict(color="black"))
    fig.update_layout(barmode="stack", height=380, xaxis_title="Hour")
    st.plotly_chart(fig, width="stretch")
    st.line_chart(pd.Series(d_["E"][k], name="tank kWh"))

with tabs[5]:
    st.write("Chronological 8760-hour check of the Pareto designs")
    order = np.argsort(-(-res["F"][:, 0]))[: int(nver)]
    rows = []
    for j in order:
        v = B.verify_design(res["X"][j], ctx)
        rows.append(dict(**{k: round(res["X"][j][n], 0) for n, k in enumerate(B.TECHS)},
                         NPV_screen=-res["F"][j, 0], NPV_8760=v["npv"], EENS_8760=v["eens_worst"],
                         verdict="feasible" if v["passed"] and v["npv"] > 0 else "fails"))
    st.caption(f"Verification year: {ctx.bank.ver['label']}")
    st.dataframe(pd.DataFrame(rows), width="stretch")

with tabs[6]:
    skey = repr(p) + repr(tuple(np.round(x, 6)))
    if st.session_state.get("sens_key") != skey:
        st.session_state["sens_key"] = skey
        st.session_state["sens"] = X.run_sensitivity(x, bank, p)
    sdf = st.session_state["sens"]
    base_npv = sdf["npv_base"].iloc[0]
    fig = go.Figure()
    fig.add_bar(y=sdf["case"], x=(sdf["npv_low"] - base_npv) / 1e7, orientation="h", name="first value")
    fig.add_bar(y=sdf["case"], x=(sdf["npv_high"] - base_npv) / 1e7, orientation="h", name="second value")
    fig.update_layout(barmode="overlay", xaxis_title="Change in NPV (Rs crore)", height=420)
    st.plotly_chart(fig, width="stretch")
    st.dataframe((sdf.set_index("case") / 1e6).round(2).rename(columns=lambda c: c + " (Rs million)"), width="stretch")

with tabs[7]:
    st.write("Everything below is generated from the data and settings currently in the app, for any case study. "
             "Press the button once after the optimization; the figures and the workbook then stay available to download.")
    sig = repr(p) + repr(tuple(np.round(x, 6))) + str(len(res["history"])) + str(int(nver)) + str(len(df))
    if st.button("Prepare figures and Excel workbook", type="primary"):
        with st.spinner("Building figures and workbook (about a minute)..."):
            st.session_state["bundle"] = X.build_bundle(df, bank, p, ctx, res, i, x, rep, np.array(ub, float), settings,
                                                        tdf, int(nver), sdf, ok)
            st.session_state["bundle_sig"] = sig
    bd = st.session_state.get("bundle")
    if bd is None:
        st.info("Not prepared yet.")
    else:
        if st.session_state.get("bundle_sig") != sig:
            st.warning("Settings or results changed since these files were prepared. Press the button again to refresh them.")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Download results workbook (.xlsx)", bd["xlsx"], "vpp_sizing_results.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        c2.download_button("Download all figures (PNG, zip)", bd["zip_png"], "vpp_figures_png.zip", "application/zip")
        c3.download_button("Download all figures (PDF, zip)", bd["zip_pdf"], "vpp_figures_pdf.zip", "application/zip")
        st.caption("The workbook holds: summary, sizing and feasibility, inputs, Pareto designs, NSGA-II history, 8,760-hour verification, yearly results, "
                   "cash flow, cost items, reliability by year, sensitivity, representative days, hardest-week dispatch and the figures.")
        for name, (png, pdf) in bd["figs"].items():
            st.image(png, caption=name.split("_", 1)[1].replace("_", " "), width=720)
            a, b = st.columns([1, 1])
            a.download_button("PNG", png, name + ".png", "image/png", key="png" + name)
            b.download_button("PDF", pdf, name + ".pdf", "application/pdf", key="pdf" + name)
