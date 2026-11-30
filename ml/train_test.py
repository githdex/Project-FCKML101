"""
ml/train_test.py  -  TRAINING + TESTING PIPELINE (run once:  python ml/train_test.py)

Pipeline (matches steps 1-8 of the problem statement):
  1. load data + check the labels against the bending-stress physics
  2. build 3 feature sets: raw / log / physics-log  (SI is a ratio -> logs turn it into a sum)
  3. train 4 models x 3 feature sets under identical conditions
  4. repeated 5-fold CV on train (reliability, not one lucky split) -> pick best model
  5. choose the decision threshold with a cost rule (missed High Risk = 5x a false alarm)
  6. test on the held-out set: accuracy / precision / recall / F1 / confusion matrix / threshold table
  7. explain: learned exponents vs the true physics exponents + permutation importance
  8. Gear A / Gear B hand-calculation check + error analysis (model error vs odd label)
Everything the Streamlit app needs is saved into ml/outputs/.
"""
import json, warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, brier_score_loss, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", Path(__file__).resolve().parent / "outputs"
COLS = ["module_mm", "teeth", "face_width_mm", "torque_Nm", "rpm", "tensile_strength_MPa", "operating_temp_C"]
TARGET, SEED = "high_risk", 42
FN_COST, FP_COST = 5, 1                       # a missed High Risk gear is the worst mistake
THRESHOLDS = [0.5, 0.4, 0.3, 0.2]
GEAR_A = dict(module_mm=4.0, teeth=36, face_width_mm=30, torque_Nm=60, rpm=1200, tensile_strength_MPa=700, operating_temp_C=50)
GEAR_B = dict(module_mm=2.5, teeth=24, face_width_mm=20, torque_Nm=150, rpm=2000, tensile_strength_MPa=500, operating_temp_C=90)


# ----------------------------------------------------------------------------- physics (shared with app.py)
def physics(df: pd.DataFrame) -> pd.DataFrame:
    """The exact hand calculation from the problem statement, vectorised."""
    m, z, b, T, rpm, sut, temp = (df[c].astype(float) for c in COLS)
    o = pd.DataFrame(index=df.index)
    o["d_mm"] = m * z                                   # 1 pitch diameter
    o["Wt_N"] = 2 * T * 1000 / o["d_mm"]                # 2 tooth load (T in N.mm)
    o["Y"] = 0.154 - 0.912 / z                          # 3 Lewis form factor
    o["sigma_b"] = o["Wt_N"] / (b * m * o["Y"])         # 4 bending stress
    o["sigma_allow"] = sut / 2.5                        # 5 allowable stress
    o["speed_f"] = 1 + 0.00005 * (rpm - 500)
    o["temp_f"] = 1 + 0.0015 * np.maximum(temp - 40, 0)
    o["sigma_eff"] = o["sigma_b"] * o["speed_f"] * o["temp_f"]
    o["SI"] = o["sigma_allow"] / o["sigma_eff"]         # 6 safety index
    o["formula_class"] = (o["SI"] < 1).astype(int)      # 1 = High Risk
    return o


def make_features(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """raw: 7 inputs | log: ln of 7 inputs | phys: ln of every factor inside the safety-index ratio."""
    if kind == "raw":
        return df[COLS].astype(float)
    if kind == "log":
        return np.log(df[COLS].astype(float))
    p = physics(df)                                     # ln SI = ln Sut + 2ln m + ln z + ln b + ln Y - ln T - ln speed_f - ln temp_f
    return pd.DataFrame({"ln_module": np.log(df.module_mm), "ln_teeth": np.log(df.teeth), "ln_face": np.log(df.face_width_mm),
                         "ln_torque": np.log(df.torque_Nm), "ln_Sut": np.log(df.tensile_strength_MPa), "ln_Y": np.log(p.Y),
                         "ln_speed_f": np.log(p.speed_f), "ln_temp_f": np.log(p.temp_f)}, index=df.index)


THEORY = {"ln_Sut": 1, "ln_module": 2, "ln_teeth": 1, "ln_face": 1, "ln_Y": 1, "ln_torque": -1, "ln_speed_f": -1, "ln_temp_f": -1}


def get_models():
    sc = lambda clf: Pipeline([("scale", StandardScaler()), ("clf", clf)])
    return {"Logistic Regression": sc(LogisticRegression(C=1.0, max_iter=5000)),
            "SVM (RBF)": sc(SVC(C=3, probability=True, random_state=SEED)),
            "Random Forest": RandomForestClassifier(300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(random_state=SEED)}


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=thr, accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred), missed_high_risk=int(fn), false_alarms=int(fp),
                TP=int(tp), TN=int(tn), cost=int(FN_COST * fn + FP_COST * fp))


def main():
    OUT.mkdir(exist_ok=True)
    # ---------------------------------------------------------------- 1. data foundation
    tr, te = pd.read_excel(DATA / "train.xlsx"), pd.read_excel(DATA / "test.xlsx")   # official 80/20 split, same for all models
    full = pd.concat([tr, te], ignore_index=True)
    ytr, yte = tr[TARGET].values, te[TARGET].values
    print(f"train {tr.shape} | test {te.shape} | High Risk share train={ytr.mean():.1%} test={yte.mean():.1%}")
    ph = physics(full)
    mism = (ph.formula_class.values != full[TARGET].values)
    print(f"Formula vs dataset label disagreement: {mism.sum()}/{len(full)} = {mism.mean():.1%}  -> label-noise ceiling ~{1 - mism.mean():.1%} accuracy")
    a, b = physics(pd.DataFrame([GEAR_A])).iloc[0], physics(pd.DataFrame([GEAR_B])).iloc[0]
    print(f"Gear A SI={a.SI:.2f} (expected 4.94) | Gear B SI={b.SI:.3f}")

    # ---------------------------------------------------------------- 2-4. model x feature-set tournament
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows, fitted = [], {}
    for fs in ["raw", "log", "phys"]:
        Xtr, Xte = make_features(tr, fs), make_features(te, fs)
        for name, mdl in get_models().items():
            cvr = cross_validate(mdl, Xtr, ytr, cv=cv, scoring=["accuracy", "roc_auc"], n_jobs=-1)
            mdl.fit(Xtr, ytr)
            p = mdl.predict_proba(Xte)[:, 1]
            m = metrics_at(yte, p, 0.5)
            rows.append(dict(model=name, features=fs, cv_acc_mean=cvr["test_accuracy"].mean(), cv_acc_std=cvr["test_accuracy"].std(),
                             cv_auc=cvr["test_roc_auc"].mean(), test_acc=m["accuracy"], test_precision=m["precision"],
                             test_recall=m["recall"], test_f1=m["f1"], test_auc=roc_auc_score(yte, p), brier=brier_score_loss(yte, p)))
            fitted[(name, fs)] = mdl
            print(f"{name:20s} {fs:5s} CV acc {rows[-1]['cv_acc_mean']:.3f}+-{rows[-1]['cv_acc_std']:.3f} | test acc {m['accuracy']:.3f} recall {m['recall']:.3f}")
    comp = pd.DataFrame(rows).sort_values(["cv_auc", "cv_acc_mean"], ascending=False).reset_index(drop=True)
    comp.to_csv(OUT / "model_comparison.csv", index=False)
    best = comp.iloc[0]                                   # chosen on CV only -> the test set stays untouched
    bname, bfs = best.model, best.features
    model, Xtr, Xte = fitted[(bname, bfs)], make_features(tr, bfs), make_features(te, bfs)
    print(f"\nBEST (by cross-validation): {bname} on '{bfs}' features")

    # ---------------------------------------------------------------- 5. threshold (chosen on out-of-fold train probs, NOT on test)
    oof = cross_val_predict(get_models()[bname], Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    oof_tab = pd.DataFrame([metrics_at(ytr, oof, t) for t in THRESHOLDS])
    thr = float(oof_tab.sort_values(["cost", "threshold"], ascending=[True, False]).iloc[0].threshold)
    pte = model.predict_proba(Xte)[:, 1]
    thr_tab = pd.DataFrame([metrics_at(yte, pte, t) for t in THRESHOLDS])
    thr_tab.to_csv(OUT / "threshold_table.csv", index=False)
    print("\nThreshold table (test set):\n", thr_tab.round(3).to_string(index=False))
    print(f"CHOSEN THRESHOLD = {thr} (min cost {FN_COST}xmissed + {FP_COST}xfalse-alarm on out-of-fold train)")

    # ---------------------------------------------------------------- 6. final test metrics
    final = metrics_at(yte, pte, thr)
    cm = confusion_matrix(yte, (pte >= thr).astype(int))
    print("\nFINAL TEST:", {k: round(v, 3) if isinstance(v, float) else v for k, v in final.items()}, "\nConfusion [[TN FP][FN TP]]:\n", cm)

    # ---------------------------------------------------------------- 7. explain
    # input importance: shuffle each ORIGINAL input and push it through the whole feature->model chain
    base, rng, raw_imp = roc_auc_score(yte, pte), np.random.RandomState(SEED), {}
    for c in COLS:
        drops = []
        for _ in range(30):
            Xp = te[COLS].copy(); Xp[c] = rng.permutation(Xp[c].values)
            drops.append(base - roc_auc_score(yte, model.predict_proba(make_features(Xp, bfs))[:, 1]))
        raw_imp[c] = float(np.mean(drops))
    raw_imp = dict(sorted(raw_imp.items(), key=lambda kv: -kv[1]))
    print("\nInput importance (AUC drop when shuffled):", {k: round(v, 3) for k, v in raw_imp.items()})
    # physics rediscovery: a plain logistic regression on the physics-log features must learn the formula's exponents
    pm = fitted[("Logistic Regression", "phys")]
    pcoef = pd.Series(pm.named_steps["clf"].coef_[0] / pm.named_steps["scale"].scale_, index=make_features(tr, "phys").columns)
    exps = -pcoef / pcoef["ln_torque"]                                  # P(high risk) ~ -ln SI, torque exponent = -1
    print("Learned exponents of ln SI vs theory:\n", pd.DataFrame({"learned": exps.round(2), "theory": pd.Series(THEORY)}))

    # ---------------------------------------------------------------- 8. error analysis (out-of-fold on all 600 designs)
    Xall = make_features(full, bfs)
    oof_all = cross_val_predict(get_models()[bname], Xall, full[TARGET].values, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    err = full.copy(); err["P_high_risk"] = oof_all; err["SI_formula"] = ph.SI; err["formula_class"] = ph.formula_class
    err["model_class"] = (oof_all >= 0.5).astype(int)
    err = err[err.model_class != err[TARGET]].copy()
    err["verdict"] = np.where(err.model_class == err.formula_class, "ODD LABEL (model agrees with physics, label disagrees)",
                              "MODEL ERROR (model disagrees with physics)")
    err["log_dist_to_SI1"] = np.abs(np.log(err.SI_formula))
    err = err.sort_values("log_dist_to_SI1", ascending=False)
    err.to_csv(OUT / "error_analysis.csv", index=False)
    print(f"\nOut-of-fold misclassified: {len(err)} | odd labels: {(err.verdict.str.startswith('ODD')).sum()} | model errors: {(err.verdict.str.startswith('MODEL')).sum()}")
    print("Example:\n", err.head(1).T.to_string())

    # ---------------------------------------------------------------- Gear B with the final model
    gb = pd.DataFrame([GEAR_B]); pb = float(model.predict_proba(make_features(gb, bfs))[:, 1][0])
    print(f"\nGEAR B: hand SI={b.SI:.3f} -> {'High Risk' if b.SI < 1 else 'Safer'} | model P(High Risk)={pb:.3f} -> {'High Risk' if pb >= thr else 'Safer'}")

    # ---------------------------------------------------------------- save for the app
    joblib.dump(dict(model=model, features=bfs, threshold=thr, model_name=bname), OUT / "model.joblib")
    summary = dict(best_model=bname, features=bfs, threshold=thr, fn_cost=FN_COST, fp_cost=FP_COST, label_formula_disagreement=float(mism.mean()),
                   final_test=final, confusion=cm.tolist(), importance=raw_imp, cv_acc_mean=float(best.cv_acc_mean), cv_acc_std=float(best.cv_acc_std),
                   exponents={"learned": exps.round(3).to_dict(), "theory": THEORY},
                   gearB=dict(SI=float(b.SI), P=pb), n_odd_labels=int(err.verdict.str.startswith("ODD").sum()), n_model_errors=int(err.verdict.str.startswith("MODEL").sum()))
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)

    # plots
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(cm, cmap="Blues"); ax[0].set_title(f"Confusion matrix (thr={thr})")
    for (i, j), v in np.ndenumerate(cm): ax[0].text(j, i, v, ha="center", va="center", fontsize=16)
    ax[0].set_xticks([0, 1], ["Safer", "High Risk"]); ax[0].set_yticks([0, 1], ["Safer", "High Risk"]); ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("Actual")
    for lbl, (nm, f) in {"best": (bname, bfs), "RF raw": ("Random Forest", "raw")}.items():
        pp = fitted[(nm, f)].predict_proba(make_features(te, f))[:, 1]; fpr, tpr, _ = roc_curve(yte, pp); ax[1].plot(fpr, tpr, label=f"{nm} / {f}")
    ax[1].plot([0, 1], [0, 1], "k:"); ax[1].legend(); ax[1].set_title("ROC (test)")
    ax[2].barh(list(raw_imp)[::-1], list(raw_imp.values())[::-1]); ax[2].set_title("Input importance (AUC drop)")
    plt.tight_layout(); plt.savefig(OUT / "evaluation.png", dpi=130); plt.close()
    print("\nSaved model + results to", OUT)


if __name__ == "__main__":
    main()