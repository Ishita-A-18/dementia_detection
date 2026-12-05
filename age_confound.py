"""
Age confound check.

In Pitt, the dementia group is ~7 years older than controls, and age alone
predicts the label (AUC ~0.72). This script tests whether the language
models are just learning age:
  1. age only, handcrafted features, handcrafted + age (repeated grouped CV)
  2. an age-matched subset: speakers binned into 5-year age bins and the
     larger class subsampled within each bin (5 random subsamples x 2 CV repeats).

Run after dementia_detection_pipeline.py (reads results/features_dementia.csv).
Usage: python age_confound.py
Output: results/age_confound_dementia.csv
"""
import numpy as np, pandas as pd
from dementia.data import load_corpus
from dementia.evaluation import run_cv, tabular_models, tfidf_models
from dementia.features import FEATURE_GROUPS, columns_for
f = pd.read_csv("results/features_dementia.csv"); df = load_corpus()
assert (f.id.values == df.id.values).all()
feat_cols = columns_for(FEATURE_GROUPS)
ok = f.age.notna().values
f, df = f[ok].reset_index(drop=True), df[ok].reset_index(drop=True)
y, g = f.label.values, f.speaker_id.values
LR = tabular_models()["LogReg"]
rows = []
def show(r):
    print(r.short()); s_ = r.summary(); rows.append({"analysis": r.name, "auc_mean": s_["auc_mean"], "auc_std": s_["auc_std"], "accuracy_mean": s_["accuracy_mean"]})
show(run_cv("handcrafted (age known subset)", LR, f[feat_cols].values, y, g))
show(run_cv("age only", LR, f[["age"]].values, y, g))
show(run_cv("handcrafted + age", LR, f[feat_cols + ["age"]].values, y, g))
# age-matched subset: 5-year bins, subsample larger class within each bin (speaker-level)
res = {"feat": [], "tfidf": [], "age": []}
for s in range(5):
    rng = np.random.default_rng(s)
    spk = f.groupby("speaker_id").agg(label=("label", "max"), age=("age", "min")).reset_index()
    spk["bin"] = (spk.age // 5).astype(int)
    keep = []
    for b, grp in spk.groupby("bin"):
        a, c = grp[grp.label == 1], grp[grp.label == 0]
        n = min(len(a), len(c))
        keep += list(rng.choice(a.speaker_id, n, replace=False)) + list(rng.choice(c.speaker_id, n, replace=False))
    m = f.speaker_id.isin(keep).values
    fm, dm = f[m], df[m]
    if s == 0:
        print(f"age-matched: {m.sum()} transcripts, {len(keep)} speakers; mean age dementia {fm[fm.label==1].age.mean():.1f} control {fm[fm.label==0].age.mean():.1f}")
    ym, gm = fm.label.values, fm.speaker_id.values
    res["feat"].append(run_cv("", LR, fm[feat_cols].values, ym, gm, n_repeats=2, seed=s).per_repeat.auc.mean())
    res["tfidf"].append(run_cv("", tfidf_models()["TF-IDF + LogReg"], dm.text.values, ym, gm, n_repeats=2, seed=s).per_repeat.auc.mean())
    res["age"].append(run_cv("", LR, fm[["age"]].values, ym, gm, n_repeats=2, seed=s).per_repeat.auc.mean())
names = {"feat": "age-matched: handcrafted + LogReg", "tfidf": "age-matched: TF-IDF + LogReg", "age": "age-matched: age only"}
for k, v in res.items():
    print(f"{names[k]:<36} AUC {np.mean(v):.3f} +/- {np.std(v, ddof=1):.3f}")
    rows.append({"analysis": names[k], "auc_mean": np.mean(v), "auc_std": np.std(v, ddof=1)})
pd.DataFrame(rows).to_csv("results/age_confound_dementia.csv", index=False)
print("Saved -> results/age_confound_dementia.csv")
