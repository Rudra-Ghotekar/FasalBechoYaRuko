"""Reusable scoring code (also to be copied into the Django ml_prediction app).
The bundle is a dict saved by 16_train_final.py with joblib."""
import numpy as np
import pandas as pd

BAND_CUTS = [0.0, 0.15, 0.40, 1.01]
BAND_NAMES = ["Low", "Medium", "High"]


def band_of(p):
    return pd.cut(np.asarray(p), BAND_CUTS, labels=BAND_NAMES, right=False)


def score(bundle, df):
    """df must contain the bundle's feature columns plus 'week'.
    Returns probabilities: seasonal part, LightGBM part and the 50/50 blend."""
    s = df["week"].map(bundle["week_rate"]).fillna(bundle["base_rate"]).to_numpy()
    m = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    out = pd.DataFrame({"p_seasonal": s, "p_lgbm": m, "p_blend": 0.5 * s + 0.5 * m},
                       index=df.index)
    out["band"] = band_of(out.p_blend)
    return out


def top_factors(bundle, df, k=3):
    """Main LightGBM features pushing the risk up or down for each row."""
    contrib = bundle["model"].predict(df[bundle["features"]], pred_contrib=True)[:, :-1]
    names = np.array(bundle["features"])
    rows = []
    for i in range(len(df)):
        idx = np.argsort(-np.abs(contrib[i]))[:k]
        rows.append("; ".join(
            f"{names[j]}={df[names[j]].iloc[i]:.3g} ({'raises' if contrib[i][j] > 0 else 'lowers'} risk)"
            for j in idx))
    return rows
