import os
import sys
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, QED, RDConfig, rdMolDescriptors

# Import RDKit's built-in Synthetic Accessibility (SA) scorer
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

# Import BBBOracle directly from src/bbb_oracle.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from bbb_oracle import BBBOracle  # noqa: E402

IN_CSV = "data/phase1_grown/grown_candidates.csv"
OUT_ALL_CSV = "data/phase2_filtered/all_scored_phase2.csv"
OUT_PASS_CSV = "data/phase2_filtered/filtered_candidates.csv"

BBB_WEIGHTS_PATH = "checkpoints/bbb_gnn.pt"
BBB_SCALER_PATH = "checkpoints/bbb_scaler.joblib"

# Strict CNS & MedChem filter thresholds
MW_MIN, MW_MAX = 320.0, 420.0
LOGP_MIN, LOGP_MAX = 1.5, 3.5
TPSA_MAX = 80.0
HBD_MAX = 2
CNS_MPO_MIN = 4.0
QED_MIN = 0.60
SA_MAX = 3.5
BBB_MIN = 0.75

# SMARTS to catch unstable geminal acetals / hemiaminals (O-C-O or N-C-O)
UNSTABLE_GEMINAL = Chem.MolFromSmarts("[OX2,NX3;!$(NC=O)]-[CX4]-[OX2]")
# SMARTS proxy for strongly basic aliphatic amines (pKa > 9)
BASIC_AMINE = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(Nc);!$(N=*)][CX4]")

def build_medchem_catalogs():
    """Initialize RDKit PAINS and Brenk structural alert catalogs."""
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    return pains_cat, brenk_cat

def linear_desirability(val: float, low_ok: float, high_bad: float) -> float:
    """Piecewise linear desirability function decreasing from 1 (<= low_ok) to 0 (>= high_bad)."""
    if val <= low_ok:
        return 1.0
    if val >= high_bad:
        return 0.0
    return (high_bad - val) / (high_bad - low_ok)

def compute_pfizer_cns_mpo(mol: Chem.Mol, mw: float, logp: float, tpsa: float, hbd: int) -> float:
    """
    Compute the 6-component Pfizer CNS MPO score (0.0 to 6.0).
    Uses LogP as a neutral-state proxy for LogD and a SMARTS proxy for basic pKa.
    """
    s_logp = linear_desirability(logp, 3.0, 5.0)
    s_logd = linear_desirability(logp, 2.0, 4.0)
    s_mw = linear_desirability(mw, 360.0, 500.0)
    s_hbd = linear_desirability(float(hbd), 0.5, 3.5)

    # TPSA bell-shaped desirability: 1.0 in [40, 90], ramping down to 0 at 20 and 120
    if 40.0 <= tpsa <= 90.0:
        s_tpsa = 1.0
    elif tpsa < 40.0:
        s_tpsa = max(0.0, (tpsa - 20.0) / 20.0)
    else:
        s_tpsa = max(0.0, (120.0 - tpsa) / 30.0)

    # Basic pKa proxy: penalize strongly basic aliphatic amines slightly
    s_pka = 0.5 if mol.HasSubstructMatch(BASIC_AMINE) else 1.0

    return round(s_logp + s_logd + s_mw + s_tpsa + s_hbd + s_pka, 3)

def main() -> None:
    if not os.path.exists(IN_CSV):
        raise FileNotFoundError(f"Missing Phase 1 output: {IN_CSV}")

    df = pd.read_csv(IN_CSV)
    print(f"=== PHASE 2: CNS ADMET & BBB ORACLE FILTERING ({len(df)} analogues) ===")

    pains_cat, brenk_cat = build_medchem_catalogs()

    cns_mpo_list = []
    sa_list = []
    pains_list = []
    brenk_list = []
    geminal_list = []
    qed_list = []

    for smi in df["smiles"]:
        mol = Chem.MolFromSmiles(smi)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)

        cns_mpo_list.append(compute_pfizer_cns_mpo(mol, mw, logp, tpsa, hbd))
        sa_list.append(round(float(sascorer.calculateScore(mol)), 3))
        qed_list.append(round(float(QED.qed(mol)), 3))
        pains_list.append(pains_cat.HasMatch(mol))
        brenk_list.append(brenk_cat.HasMatch(mol))
        geminal_list.append(mol.HasSubstructMatch(UNSTABLE_GEMINAL))

    df["cns_mpo"] = cns_mpo_list
    df["sa_score"] = sa_list
    df["qed"] = qed_list
    df["pains_alert"] = pains_list
    df["brenk_alert"] = brenk_list
    df["unstable_acetal_alert"] = geminal_list

    # Score BBB permeability directly with the trained GNN oracle
    oracle = BBBOracle(weights_path=BBB_WEIGHTS_PATH, scaler_path=BBB_SCALER_PATH)
    print(f"Loaded BBBOracle on {oracle.device}")
    df["bbb_prob"] = np.round(oracle.predict_proba(df["smiles"].tolist(), batch_size=128), 4)

    # Apply stepwise funnel flags
    df["pass_cns_box"] = (
        df["mw"].between(MW_MIN, MW_MAX)
        & df["logp"].between(LOGP_MIN, LOGP_MAX)
        & (df["tpsa"] <= TPSA_MAX)
        & (df["hbd"] <= HBD_MAX)
    )
    df["pass_medchem"] = (
        (~df["pains_alert"])
        & (~df["brenk_alert"])
        & (~df["unstable_acetal_alert"])
        & (df["cns_mpo"] >= CNS_MPO_MIN)
        & (df["qed"] >= QED_MIN)
    )
    df["pass_sa"] = df["sa_score"] <= SA_MAX
    df["pass_bbb"] = df["bbb_prob"] >= BBB_MIN
    df["pass_all"] = df["pass_cns_box"] & df["pass_medchem"] & df["pass_sa"] & df["pass_bbb"]

    # Composite Phase 2 ranking score (higher is better)
    sa_norm = np.clip((6.0 - df["sa_score"]) / 5.0, 0.0, 1.0)
    df["phase2_score"] = np.round(
        0.35 * df["bbb_prob"]
        + 0.30 * (df["cns_mpo"] / 6.0)
        + 0.20 * df["qed"]
        + 0.15 * sa_norm,
        4,
    )

    # Print stepwise funnel statistics
    n0 = len(df)
    n1 = int(df["pass_cns_box"].sum())
    n2 = int((df["pass_cns_box"] & df["pass_medchem"]).sum())
    n3 = int((df["pass_cns_box"] & df["pass_medchem"] & df["pass_sa"]).sum())
    n4 = int(df["pass_all"].sum())

    print("\n--- Stepwise Filtering Funnel ---")
    print(f"  0. Input (Phase 1 analogues)           : {n0:4d}")
    print(f"  1. Strict CNS box (MW/LogP/TPSA/HBD)   : {n1:4d}")
    print(f"  2. + MedChem (PAINS/Brenk/MPO/QED)     : {n2:4d}")
    print(f"  3. + Synthetic Accessibility (SA<={SA_MAX}) : {n3:4d}")
    print(f"  4. + BBBOracle (P(BBB+) >= {BBB_MIN})       : {n4:4d}")

    os.makedirs(os.path.dirname(OUT_ALL_CSV), exist_ok=True)
    df.to_csv(OUT_ALL_CSV, index=False)

    survivors = df[df["pass_all"]].sort_values("phase2_score", ascending=False).reset_index(drop=True)
    survivors.to_csv(OUT_PASS_CSV, index=False)

    print(f"\nSaved all scored analogues -> {OUT_ALL_CSV}")
    print(f"Saved Phase 2 survivors    -> {OUT_PASS_CSV}")

    if not survivors.empty:
        print("\n--- Survivors per Seed ---")
        print(survivors["seed_id"].value_counts().to_string())
        print("\n--- Top 10 Survivors ---")
        cols = ["grown_id", "mw", "logp", "tpsa", "cns_mpo", "qed", "sa_score", "bbb_prob", "phase2_score"]
        print(survivors[cols].head(10).to_string(index=False))
    else:
        print("\n[WARN] 0 survivors passed all filters. Check which step dropped the candidates above.")

if __name__ == "__main__":
    main()