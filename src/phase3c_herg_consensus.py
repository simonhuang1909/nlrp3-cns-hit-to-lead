import contextlib
import io
import os
import time
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from tdc.single_pred import Tox

RDLogger.DisableLog("rdApp.*")

IN_CSV = "data/phase3_docking/phase3b_safety_results.csv"
CHECKPOINT_PATH = "checkpoints/herg_karim_oracle.joblib"
OUT_ALL_CSV = "data/phase3_docking/phase3c_herg_consensus_results.csv"
OUT_SHORTLIST_CSV = "data/phase3_docking/final_shortlist_consensus.csv"

FP_RADIUS = 2
FP_SIZE = 2048
SEED = 42

# Consensus safety thresholds
HERG_KARIM_MAX = 0.50
HERG_CONSENSUS_MAX = 0.50
DILI_MAX = 0.50
AMES_MAX = 0.50

def get_physchem(mol) -> np.ndarray:
    """Compute the 8 physicochemical descriptors matching train_admet_oracles.py."""
    return np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol),
            Descriptors.FractionCSP3(mol),
        ],
        dtype=np.float32,
    )

def featurize_smiles(smiles_list: list[str], mfpgen) -> tuple[np.ndarray, list[int]]:
    """Convert valid SMILES to concatenated Morgan FP + physicochemical features."""
    X, valid_idx = [], []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fp = mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)
            X.append(np.concatenate([fp, get_physchem(mol)]))
            valid_idx.append(idx)
    return np.asarray(X, dtype=np.float32), valid_idx

def featurize_tdc_df(df: pd.DataFrame, mfpgen) -> tuple[np.ndarray, np.ndarray]:
    df = df.dropna(subset=["Drug", "Y"]).reset_index(drop=True)
    X, valid_idx = featurize_smiles(df["Drug"].tolist(), mfpgen)
    y = df.iloc[valid_idx]["Y"].astype(int).to_numpy()
    return X, y

def load_or_train_herg_karim(mfpgen):
    """Load cached hERG_Karim oracle or train/evaluate it on TDC scaffold split."""
    if os.path.exists(CHECKPOINT_PATH):
        artifact = joblib.load(CHECKPOINT_PATH)
        m = artifact["metrics"]
        print(
            f"Loaded cached hERG_Karim oracle ({artifact['n_samples']} cmpds | "
            f"Test ROC-AUC: {m['test_roc_auc']:.4f} | PR-AUC: {m['test_pr_auc']:.4f})"
        )
        return artifact["model"]

    t0 = time.time()
    os.makedirs("data/tdc", exist_ok=True)
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)

    print("Downloading & training hERG_Karim oracle (TDC Scaffold Split)...")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        data = Tox(name="hERG_Karim", path="data/tdc")
        splits = data.get_split(method="scaffold")

    train_val_df = pd.concat([splits["train"], splits["valid"]], ignore_index=True)
    test_df = splits["test"]

    X_tr, y_tr = featurize_tdc_df(train_val_df, mfpgen)
    X_te, y_te = featurize_tdc_df(test_df, mfpgen)

    # Evaluate on scaffold test split
    eval_model = RandomForestClassifier(
        n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=-1
    )
    eval_model.fit(X_tr, y_tr)
    probs = eval_model.predict_proba(X_te)[:, 1]
    roc = float(roc_auc_score(y_te, probs))
    pr = float(average_precision_score(y_te, probs))

    # Fit final model on all available molecules
    X_all = np.vstack([X_tr, X_te])
    y_all = np.concatenate([y_tr, y_te])
    pos_rate = float(y_all.mean())

    final_model = RandomForestClassifier(
        n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=-1
    )
    final_model.fit(X_all, y_all)

    artifact = {
        "endpoint": "hERG_Karim",
        "fp_radius": FP_RADIUS,
        "fp_size": FP_SIZE,
        "n_samples": int(len(y_all)),
        "pos_rate": round(pos_rate, 4),
        "metrics": {"test_roc_auc": roc, "test_pr_auc": pr},
        "model": final_model,
    }
    joblib.dump(artifact, CHECKPOINT_PATH, compress=3)
    print(
        f"Trained & saved hERG_Karim ({len(y_all)} cmpds, {100 * pos_rate:.1f}% pos) "
        f"in {time.time() - t0:.1f}s | Test ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}"
    )
    return final_model

def main() -> None:
    if not os.path.exists(IN_CSV):
        raise FileNotFoundError(f"Missing Phase 3b results: {IN_CSV}")

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_SIZE)
    model = load_or_train_herg_karim(mfpgen)

    df = pd.read_csv(IN_CSV)
    X_leads, valid_idx = featurize_smiles(df["smiles"].tolist(), mfpgen)
    if len(valid_idx) != len(df):
        raise ValueError("Some SMILES in phase3b_safety_results.csv failed to parse.")

    df["herg_karim"] = np.round(model.predict_proba(X_leads)[:, 1].astype(float), 4)
    df["herg_consensus"] = np.round(0.5 * (df["herg"] + df["herg_karim"]), 4)

    # Apply consensus safety & final pass flags (preserving original columns)
    df["pass_safety_consensus"] = (
        (df["herg_karim"] < HERG_KARIM_MAX)
        & (df["herg_consensus"] < HERG_CONSENSUS_MAX)
        & (df["dili"] < DILI_MAX)
        & (df["ames"] < AMES_MAX)
    )
    df["pass_final_consensus"] = (
        df["pass_3d"].astype(bool)
        & df["pass_adme"].astype(bool)
        & df["pass_safety_consensus"]
    )

    # Recompute composite score using herg_consensus
    safety_margin_cons = (
        (1.0 - df["herg_consensus"])
        + (1.0 - df["dili"])
        + (1.0 - df["ames"])
        + (1.0 - df["cyp3a4"])
        + (1.0 - df["pgp"])
    ) / 5.0
    df["safety_adme_score_consensus"] = np.round(safety_margin_cons, 4)
    df["final_lead_score_consensus"] = np.round(
        0.70 * df["phase3_score"] + 0.30 * df["safety_adme_score_consensus"],
        4,
    )

    df = df.sort_values(
        ["pass_final_consensus", "final_lead_score_consensus"], ascending=[False, False]
    ).reset_index(drop=True)
    df.to_csv(OUT_ALL_CSV, index=False)

    shortlist = df[df["pass_final_consensus"]].copy().reset_index(drop=True)
    shortlist.to_csv(OUT_SHORTLIST_CSV, index=False)

    # Print comparison summary
    p3 = df[df["pass_3d"].astype(bool)]
    print("\n=== PHASE 3C: hERG CONSENSUS AUDIT SUMMARY ===")
    print(f"  3D-passing leads                       : {len(p3):3d}")
    print(f"  Original hERG (655 cmpds) >= 0.50      : {int((p3['herg'] >= 0.50).sum()):3d} / {len(p3)}")
    print(f"  hERG_Karim (13.4k cmpds)  >= 0.50      : {int((p3['herg_karim'] >= 0.50).sum()):3d} / {len(p3)}")
    print(f"  hERG Consensus            >= 0.50      : {int((p3['herg_consensus'] >= 0.50).sum()):3d} / {len(p3)}")
    print(f"  Final consensus clean leads (all pass) : {len(shortlist):3d}")

    cols = [
        "grown_id", "seed_id", "vina_mean", "bbb_prob",
        "herg", "herg_karim", "herg_consensus", "dili", "ames",
        "final_lead_score_consensus",
    ]
    print(f"\nSaved full table -> {OUT_ALL_CSV}")
    print(f"Saved shortlist  -> {OUT_SHORTLIST_CSV}")

    if not shortlist.empty:
        print("\n--- Top 15 Consensus Clean Leads ---")
        print(shortlist[cols].head(15).to_string(index=False))

        print("\n--- Best Consensus Clean Lead per Parent Scaffold ---")
        best_per_seed = shortlist.groupby("seed_id", as_index=False).first()
        print(best_per_seed[cols].to_string(index=False))
    else:
        print("\n[WARN] 0 candidates passed consensus safety. Showing top 10 by consensus score:")
        print(df[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()