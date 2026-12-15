import os
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

IN_CSV = "data/phase3_docking/phase3_ensemble_results.csv"
CHECKPOINT_PATH = "checkpoints/admet_oracles.joblib"
OUT_ALL_CSV = "data/phase3_docking/phase3b_safety_results.csv"
OUT_SHORTLIST_CSV = "data/phase3_docking/final_shortlist.csv"

# ADME, Safety & 3D thresholds (consistent with the seed generation project)
HERG_MAX = 0.50
DILI_MAX = 0.50
AMES_MAX = 0.50
CYP3A4_MAX = 0.50
PGP_MAX = 0.50
SOLUBILITY_MIN = -5.0  # LogS (mol/L)
VINA_MEAN_MAX = -8.0   # kcal/mol

def get_physchem(mol) -> np.ndarray:
    """Compute the exact 8 physicochemical descriptors expected by admet_oracles.joblib."""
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

def featurize_smiles(smiles_list: list[str], fp_radius: int, fp_size: int) -> np.ndarray:
    """Generate concatenated Morgan fingerprint + physicochemical feature matrix."""
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=fp_radius, fpSize=fp_size)
    features = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi}")
        fp = mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)
        physchem = get_physchem(mol)
        features.append(np.concatenate([fp, physchem]))
    return np.asarray(features, dtype=np.float32)

def main() -> None:
    if not os.path.exists(IN_CSV):
        raise FileNotFoundError(f"Missing Phase 3 results: {IN_CSV}")
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Missing ADMET checkpoint: {CHECKPOINT_PATH}. "
            "Copy admet_oracles.joblib from nlrp3-cns-generation/checkpoints/."
        )

    df = pd.read_csv(IN_CSV)
    artifact = joblib.load(CHECKPOINT_PATH)
    oracles = artifact["oracles"]

    print(f"=== PHASE 3B: ADME & TOXICITY SAFETY AUDIT ({len(df)} leads) ===")
    X = featurize_smiles(
        df["smiles"].tolist(),
        fp_radius=int(artifact.get("fp_radius", 2)),
        fp_size=int(artifact.get("fp_size", 2048)),
    )

    col_map = {
        "Solubility_AqSolDB": "solubility",
        "CYP3A4_Veith": "cyp3a4",
        "Pgp_Broccatelli": "pgp",
        "hERG": "herg",
        "DILI": "dili",
        "AMES": "ames",
    }

    for endpoint_name, col_name in col_map.items():
        entry = oracles[endpoint_name]
        model = entry["model"]
        if entry["task"] == "regression":
            preds = model.predict(X)
        else:
            preds = model.predict_proba(X)[:, 1]
        df[col_name] = np.round(preds.astype(float), 4)

    # Apply ADME, Safety, and 3D criteria
    df["pass_3d"] = (df["vina_mean"] <= VINA_MEAN_MAX) & (df["arg578_both"].astype(bool))
    df["pass_adme"] = (
        (df["cyp3a4"] < CYP3A4_MAX)
        & (df["pgp"] < PGP_MAX)
        & (df["solubility"] >= SOLUBILITY_MIN)
    )
    df["pass_safety"] = (
        (df["herg"] < HERG_MAX)
        & (df["dili"] < DILI_MAX)
        & (df["ames"] < AMES_MAX)
    )
    df["pass_final"] = df["pass_3d"] & df["pass_adme"] & df["pass_safety"]

    # Composite safety & ADME margin score (higher = safer)
    safety_margin = (
        (1.0 - df["herg"])
        + (1.0 - df["dili"])
        + (1.0 - df["ames"])
        + (1.0 - df["cyp3a4"])
        + (1.0 - df["pgp"])
    ) / 5.0
    df["safety_adme_score"] = np.round(safety_margin, 4)

    # Final integrated lead score: 70% Phase 3 (3D + CNS/ADMET) + 30% Safety/ADME margin
    df["final_lead_score"] = np.round(
        0.70 * df["phase3_score"] + 0.30 * df["safety_adme_score"],
        4,
    )

    df = df.sort_values(["pass_final", "final_lead_score"], ascending=[False, False]).reset_index(drop=True)
    df.to_csv(OUT_ALL_CSV, index=False)

    shortlist = df[df["pass_final"]].copy().reset_index(drop=True)
    shortlist.to_csv(OUT_SHORTLIST_CSV, index=False)

    # Summary statistics
    print("\n--- Safety & ADME Audit Funnel ---")
    print(f"  0. Phase 3 docked leads                        : {len(df):3d}")
    print(f"  1. Pass 3D (Vina <= {VINA_MEAN_MAX} & ARG578 both)     : {int(df['pass_3d'].sum()):3d}")
    print(f"  2. + Pass ADME (CYP3A4/P-gp < 0.5, LogS >= -5) : {int((df['pass_3d'] & df['pass_adme']).sum()):3d}")
    print(f"  3. + Pass Safety (hERG/DILI/AMES < 0.5)        : {len(shortlist):3d}")

    print("\n--- Failure Breakdown (among 3D-passing leads) ---")
    p3 = df[df["pass_3d"]]
    print(f"  hERG >= {HERG_MAX}      : {int((p3['herg'] >= HERG_MAX).sum()):2d} / {len(p3)}")
    print(f"  DILI >= {DILI_MAX}      : {int((p3['dili'] >= DILI_MAX).sum()):2d} / {len(p3)}")
    print(f"  AMES >= {AMES_MAX}      : {int((p3['ames'] >= AMES_MAX).sum()):2d} / {len(p3)}")
    print(f"  CYP3A4 >= {CYP3A4_MAX}    : {int((p3['cyp3a4'] >= CYP3A4_MAX).sum()):2d} / {len(p3)}")
    print(f"  P-gp >= {PGP_MAX}      : {int((p3['pgp'] >= PGP_MAX).sum()):2d} / {len(p3)}")
    print(f"  LogS < {SOLUBILITY_MIN}     : {int((p3['solubility'] < SOLUBILITY_MIN).sum()):2d} / {len(p3)}")

    cols = [
        "grown_id", "seed_id", "vina_mean", "ddg_mean", "bbb_prob",
        "herg", "dili", "ames", "cyp3a4", "pgp", "solubility", "final_lead_score",
    ]
    print(f"\nSaved full audit -> {OUT_ALL_CSV}")
    print(f"Saved shortlist  -> {OUT_SHORTLIST_CSV}")

    if not shortlist.empty:
        print("\n--- Top 15 Clean Final Leads ---")
        print(shortlist[cols].head(15).to_string(index=False))

        print("\n--- Best Clean Lead per Parent Scaffold (for Phase 4 MD diversity) ---")
        best_per_seed = shortlist.groupby("seed_id", as_index=False).first()
        print(best_per_seed[cols].to_string(index=False))
    else:
        print("\n[WARN] 0 candidates passed all strict safety thresholds. Showing top 10 overall:")
        print(df[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()