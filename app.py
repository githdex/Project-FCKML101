"""
app.py  -  STREAMLIT APP (run:  streamlit run app.py)

One screen, four tabs:
  1. Predict      - class + P(High Risk), the hand calculation next to the model, "design rescue" suggestions, safe-region map
  2. Batch triage - upload hundreds of designs, get them ranked by risk (the real use-case in the problem statement)
  3. Evidence     - model comparison, CV, threshold table, confusion matrix, physics exponents the model re-discovered
  4. Error review - every gear where model and label disagree, tagged MODEL ERROR vs ODD LABEL
"""
import json, sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "ml"))
import train_test as tt                                     # physics(), make_features(), constants - single source of truth
from train_test import COLS, GEAR_A, GEAR_B, OUT, physics, make_features

st.set_page_config(page_title="Gear Safety Classifier", page_icon="⚙️", layout="wide")


@st.cache_resource
def load():
    if not (OUT / "model.joblib").exists():                 # first run: train automatically
        with st.spinner("Training models (one-time, ~1 min)..."):
            tt.main()
    return joblib.load(OUT / "model.joblib"), json.load(open(OUT / "summary.json"))


bundle, S = load()
MODEL, FS = bundle["model"], bundle["features"]
LABELS = {"module_mm": "Module m (mm)", "teeth": "Teeth z", "face_width_mm": "Face width b (mm)", "torque_Nm": "Torque T (N·m)",
          "rpm": "Speed (rpm)", "tensile_strength_MPa": "Tensile strength Sut (MPa)", "operating_temp_C": "Temperature (°C)"}
RANGE = {"module_mm": (1.5, 5.0, 0.05), "teeth": (18, 64, 1), "face_width_mm": (10.0, 40.0, 0.5), "torque_Nm": (10.0, 250.0, 1.0),
         "rpm": (500, 3000, 10), "tensile_strength_MPa": (350.0, 900.0, 5.0), "operating_temp_C": (25.0, 120.0, 1.0)}
DEFAULT = dict(module_mm=3.2, teeth=41, face_width_mm=25.0, torque_Nm=130.0, rpm=1700, tensile_strength_MPa=630.0, operating_temp_C=70.0)


def prob(df):                                               # P(High Risk) for a DataFrame of raw inputs
    return MODEL.predict_proba(make_features(df[COLS], FS))[:, 1]


# ------------------------------------------------------------------ sidebar: inputs
st.sidebar.title("⚙️ Gear design")
preset = st.sidebar.selectbox("Load example", ["Custom", "Gear A (textbook, safe)", "Gear B (hackathon check)"])
base = {"Custom": DEFAULT, "Gear A (textbook, safe)": GEAR_A, "Gear B (hackathon check)": GEAR_B}[preset]
x = {}
for c in COLS:
    lo, hi, step = RANGE[c]
    v = base[c]
    x[c] = st.sidebar.slider(LABELS[c], lo, hi, type(lo)(v), type(lo)(step), key=f"{preset}-{c}")
thr = st.sidebar.slider("Decision threshold (High Risk if P ≥)", 0.05, 0.95, float(S["threshold"]), 0.05,
                        help=f"Trained default {S['threshold']} - chosen because a missed risky gear costs {S['fn_cost']}x a false alarm.")
row = pd.DataFrame([x])
p = float(prob(row)[0])
ph = physics(row).iloc[0]
model_cls, formula_cls = int(p >= thr), int(ph.SI < 1)

st.title("Gear Safety Classifier")
st.caption(f"Model: **{bundle['model_name']}** on **{FS}-scaled features** · early-stage bending check (Lewis) · not a substitute for the full AGMA/ISO calculation")
t1, t2, t3, t4 = st.tabs(["🔍 Predict", "📦 Batch triage", "📊 Evidence", "🕵️ Error review"])

# ------------------------------------------------------------------ TAB 1: predict
with t1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Verdict", "🔴 HIGH RISK" if model_cls else "🟢 SAFER")
    c2.metric("P(High Risk)", f"{p:.1%}", help="Probability from the ML model")
    c3.metric("Safety Index (hand calc)", f"{ph.SI:.2f}", "≥ 1 preferred", delta_color="off")
    if model_cls == formula_cls:
        st.success(f"Model and hand calculation agree: **{'High Risk' if formula_cls else 'Safer'}**.")
    else:
        st.warning("Model and hand calculation disagree - this gear sits close to the SI = 1 boundary. **Trust the physics and run the full check.**")
    if 0.8 <= ph.SI <= 1.25:
        st.info(f"Safety Index {ph.SI:.2f} is within ±25% of the limit - labels this close to 1 can flip; verify with a full strength calculation.")
    st.progress(min(max(p, 0.0), 1.0), text=f"P(High Risk) = {p:.1%}   |   threshold = {thr:.2f}")

    a, b = st.columns([1, 1])
    with a:
        st.subheader("Hand calculation (the label rule)")
        st.dataframe(pd.DataFrame({
            "Step": ["d = m·z", "Wt = 2T/d", "Y = 0.154 − 0.912/z", "σb = Wt/(b·m·Y)", "σallow = Sut/2.5", "speed_factor", "temp_factor", "σeff = σb·sf·tf", "Safety Index"],
            "Value": [f"{ph.d_mm:.1f} mm", f"{ph.Wt_N:.0f} N", f"{ph.Y:.4f}", f"{ph.sigma_b:.1f} MPa", f"{ph.sigma_allow:.1f} MPa",
                      f"{ph.speed_f:.4f}", f"{ph.temp_f:.4f}", f"{ph.sigma_eff:.1f} MPa", f"{ph.SI:.3f}"]}), hide_index=True, use_container_width=True)

    with b:
        st.subheader("🛠 Design rescue")
        st.caption("Smallest single change (others fixed) that moves this design to Safer according to the ML model.")
        if not model_cls:
            st.write("Already Safer - nothing to fix. ✅")
        else:
            up, down = ["module_mm", "face_width_mm", "tensile_strength_MPa", "teeth"], ["torque_Nm", "rpm", "operating_temp_C"]
            out = []
            for c in up + down:
                lo, hi, _ = RANGE[c]
                grid = np.linspace(x[c], hi if c in up else lo, 120)
                g = pd.concat([row] * len(grid), ignore_index=True); g[c] = np.round(grid) if c == "teeth" else grid
                ok = np.where(prob(g) < thr)[0]
                if len(ok):
                    new = g[c].iloc[ok[0]]
                    out.append(dict(Change=LABELS[c], Now=round(x[c], 2), Needed=round(float(new), 2), Delta=f"{(new / x[c] - 1):+.0%}", _s=abs(new / x[c] - 1)))
            if out:
                st.dataframe(pd.DataFrame(out).sort_values("_s").drop(columns="_s"), hide_index=True, use_container_width=True)
            else:
                st.error("No single-input change inside the data range is enough - change two inputs together.")

    st.subheader("Safe-region map (torque × module, other inputs as set)")
    tg, mg = np.meshgrid(np.linspace(10, 250, 45), np.linspace(1.5, 5, 45))
    g = pd.concat([row] * tg.size, ignore_index=True); g["torque_Nm"], g["module_mm"] = tg.ravel(), mg.ravel()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    cs = ax.contourf(tg, mg, prob(g).reshape(tg.shape), levels=np.linspace(0, 1, 11), cmap="RdYlGn_r", alpha=0.85)
    ax.contour(tg, mg, prob(g).reshape(tg.shape), levels=[thr], colors="k", linewidths=2)
    ax.contour(tg, mg, physics(g).SI.values.reshape(tg.shape), levels=[1.0], colors="blue", linestyles="--", linewidths=1.5)
    ax.plot(x["torque_Nm"], x["module_mm"], "w*", ms=18, mec="k")
    ax.set_xlabel("Torque (N·m)"); ax.set_ylabel("Module (mm)"); fig.colorbar(cs, label="P(High Risk)")
    ax.set_title("black = model decision line · blue dashed = physics SI = 1 · ★ = your gear")
    st.pyplot(fig)

# ------------------------------------------------------------------ TAB 2: batch triage
with t2:
    st.subheader("Rank many designs at once")
    st.caption("Upload CSV/XLSX with columns: " + ", ".join(COLS))
    up = st.file_uploader("Designs", type=["csv", "xlsx"])
    if up is not None:
        df = pd.read_csv(up) if up.name.endswith("csv") else pd.read_excel(up)
        if not set(COLS) <= set(df.columns):
            st.error(f"Missing columns: {sorted(set(COLS) - set(df.columns))}")
        else:
            df["P_high_risk"] = prob(df); df["model_class"] = np.where(df.P_high_risk >= thr, "High Risk", "Safer")
            df["safety_index"] = physics(df).SI; df["needs_full_check"] = (df.safety_index.between(0.8, 1.25)) | (df.model_class != np.where(df.safety_index < 1, "High Risk", "Safer"))
            df = df.sort_values("P_high_risk", ascending=False)
            k1, k2, k3 = st.columns(3)
            k1.metric("Designs", len(df)); k2.metric("High Risk", int((df.model_class == "High Risk").sum())); k3.metric("Need full calculation", int(df.needs_full_check.sum()))
            st.dataframe(df, use_container_width=True)
            st.download_button("Download ranked CSV", df.to_csv(index=False), "ranked_designs.csv")

# ------------------------------------------------------------------ TAB 3: evidence
with t3:
    ft = S["final_test"]
    st.subheader("Held-out test result (threshold chosen on training data only)")
    k = st.columns(6)
    for col, (n, v) in zip(k, [("Accuracy", ft["accuracy"]), ("Precision", ft["precision"]), ("Recall", ft["recall"]), ("F1", ft["f1"])]):
        col.metric(n, f"{v:.3f}")
    k[4].metric("Missed High Risk", ft["missed_high_risk"]); k[5].metric("False alarms", ft["false_alarms"])
    st.write(f"**5-fold CV (×3 repeats) accuracy:** {S['cv_acc_mean']:.3f} ± {S['cv_acc_std']:.3f}  ·  "
             f"**Dataset labels disagree with the formula in {S['label_formula_disagreement']:.1%} of rows** → ~{1 - S['label_formula_disagreement']:.1%} is the best any model can score.")
    st.subheader("Model × feature-set tournament")
    st.dataframe(pd.read_csv(OUT / "model_comparison.csv").round(3), hide_index=True, use_container_width=True)
    st.caption("Same split, same CV for every row. Log features lift Logistic Regression from ~90% to ~94% - the safety index is a ratio, and logs turn ratios into sums.")
    st.subheader("Threshold study (test set)")
    st.dataframe(pd.read_csv(OUT / "threshold_table.csv").round(3), hide_index=True, use_container_width=True)
    st.image(str(OUT / "evaluation.png"))
    st.subheader("The model re-discovered the physics")
    ex = pd.DataFrame(S["exponents"]); fig, ax = plt.subplots(figsize=(7, 3)); ex.plot.bar(ax=ax); ax.axhline(0, c="k", lw=.5)
    ax.set_title("Exponents of each factor in ln(Safety Index): learned vs theory"); plt.xticks(rotation=30); st.pyplot(fig)
    imp = S["importance"]
    st.markdown(f"**Most important inputs:** {', '.join(list(imp)[:3])}.  \n"
                "• **Module** enters the bending stress squared (σb ∝ T / (m²·z·b·Y)), so a small increase in module cuts stress sharply.  \n"
                "• **Torque** enters linearly in the numerator: doubling torque doubles the stress and halves the Safety Index.")

# ------------------------------------------------------------------ TAB 4: error review
with t4:
    err = pd.read_csv(OUT / "error_analysis.csv")
    st.subheader("Where model and dataset label disagree (out-of-fold, all 600 designs)")
    st.write(f"**{len(err)}** disagreements: **{S['n_odd_labels']}** are *odd labels* (the physics formula sides with the model) and **{S['n_model_errors']}** are true *model errors* (all near SI ≈ 1).")
    st.dataframe(err.drop(columns=["model_class"]).round(3), use_container_width=True)