import os
import shutil
import subprocess
import urllib.request
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy
from vina import Vina

PDB_PATH = "data/structures/7ALV.pdb"
RECEPTOR_PDB = "data/structures/7ALV_chainA.pdb"
RECEPTOR_PDBQT = "data/structures/7ALV_chainA.pdbqt"
SEEDS_CSV = "data/seeds/top10_candidates.csv"
POSES_DIR = "data/seeds/poses"
SCORES_CSV = "data/seeds/poses/seed_docking_scores.csv"

CLEAN_CANDIDATES = [1, 2, 3, 4, 5, 6, 7, 8, 10]

BOX_SIZE = [20.0, 20.0, 20.0]
EXHAUSTIVENESS = 8
N_POSES = 5
SEED = 42

def ensure_pdb(path: str = PDB_PATH) -> None:
    """Download the 7ALV crystal structure if not already present."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://files.rcsb.org/download/7ALV.pdb"
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, path)

def extract_chain_a_and_box(pdb_path: str, out_receptor_pdb: str) -> list[float]:
    """Extract Chain A protein atoms and compute the RM5 ligand centroid."""
    rm5_coords = []
    os.makedirs(os.path.dirname(out_receptor_pdb), exist_ok=True)

    with open(pdb_path, "r") as fin, open(out_receptor_pdb, "w") as fout:
        for line in fin:
            rec = line[:6].strip()
            chain = line[21:22].strip()
            resname = line[17:20].strip()

            if rec == "ATOM" and chain == "A":
                # Keep only primary alternate location (' ' or 'A')
                if line[16] in (" ", "A"):
                    fout.write(line[:16] + " " + line[17:])
            elif rec == "HETATM" and chain == "A" and resname == "RM5":
                rm5_coords.append([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
        fout.write("END\n")

    if not rm5_coords:
        raise ValueError("RM5 ligand not found in Chain A of 7ALV.pdb.")

    center = np.mean(rm5_coords, axis=0).round(3).tolist()
    return center

def prepare_receptor_pdbqt(receptor_pdb: str, receptor_pdbqt: str) -> None:
    """Convert Chain A PDB to PDBQT using OpenBabel if available, else pure-Python fallback."""
    if os.path.exists(receptor_pdbqt):
        return

    if shutil.which("obabel") is not None:
        print("Preparing receptor PDBQT with OpenBabel (pH 7.4 polar hydrogens)...")
        cmd = [
            "obabel", "-ipdb", receptor_pdb,
            "-opdbqt", "-O", receptor_pdbqt,
            "-xr", "-p", "7.4",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return

    print("[WARN] OpenBabel not found on PATH; using pure-Python PDB-to-PDBQT fallback.")
    ad_type_map = {"C": "C", "N": "NA", "O": "OA", "S": "SA", "P": "P", "H": "HD"}
    with open(receptor_pdb, "r") as fin, open(receptor_pdbqt, "w") as fout:
        for line in fin:
            if line.startswith("ATOM"):
                elem = line[76:78].strip().upper()
                if not elem:
                    elem = "".join(c for c in line[12:16] if c.isalpha())[:1].upper()
                if elem == "H":
                    continue
                ad_type = ad_type_map.get(elem, "C")
                fout.write(f"{line[:54]}  1.00  0.00     0.000 {ad_type:<2s}\n")

def smiles_to_pdbqt_string(smiles: str) -> str:
    """Generate a 3D conformer with RDKit and convert it to a PDBQT string via Meeko."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    if AllChem.EmbedMolecule(mol, params) != 0:
        AllChem.EmbedMolecule(mol, randomSeed=SEED)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)

    preparator = MoleculePreparation()
    mol_setups = preparator.prepare(mol)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko conversion failed: {err}")
    return pdbqt_str

def detect_smiles_column(df: pd.DataFrame) -> str:
    """Find the SMILES column name in top10_candidates.csv."""
    for col in df.columns:
        if col.lower() in {"smiles", "canonical_smiles", "smi"}:
            return col
    raise KeyError(f"No SMILES column found in {SEEDS_CSV}. Columns: {list(df.columns)}")

def main() -> None:
    if not os.path.exists(SEEDS_CSV):
        raise FileNotFoundError(
            f"Missing '{SEEDS_CSV}'. Copy top10_candidates.csv from nlrp3-cns-generation/data/."
        )

    ensure_pdb()
    center = extract_chain_a_and_box(PDB_PATH, RECEPTOR_PDB)
    prepare_receptor_pdbqt(RECEPTOR_PDB, RECEPTOR_PDBQT)
    os.makedirs(POSES_DIR, exist_ok=True)

    df = pd.read_csv(SEEDS_CSV)
    smi_col = detect_smiles_column(df)

    print(f"Docking box center (RM5 centroid): {center}, size: {BOX_SIZE}")
    v = Vina(sf_name="vina", seed=SEED, verbosity=0)
    v.set_receptor(RECEPTOR_PDBQT)
    v.compute_vina_maps(center=center, box_size=BOX_SIZE)

    results = []
    for cid in CLEAN_CANDIDATES:
        idx = cid - 1
        if idx >= len(df):
            print(f"[SKIP] Candidate #{cid} out of range in {SEEDS_CSV}")
            continue

        smi = str(df.iloc[idx][smi_col])
        out_pose = os.path.join(POSES_DIR, f"candidate_{cid}.pdbqt")

        try:
            lig_pdbqt = smiles_to_pdbqt_string(smi)
            v.set_ligand_from_string(lig_pdbqt)
            v.dock(exhaustiveness=EXHAUSTIVENESS, n_poses=N_POSES)
            energies = v.energies(n_poses=1)
            best_affinity = float(energies[0][0])
            v.write_poses(out_pose, n_poses=N_POSES, overwrite=True)

            print(f"  Candidate #{cid:2d} | Vina = {best_affinity:6.2f} kcal/mol | saved -> {out_pose}")
            results.append({
                "candidate": f"Candidate #{cid}",
                "smiles": smi,
                "vina_kcal_mol": round(best_affinity, 3),
                "pose_path": out_pose,
            })
        except Exception as exc:
            print(f"  [ERROR] Candidate #{cid}: {exc}")

    res_df = pd.DataFrame(results)
    res_df.to_csv(SCORES_CSV, index=False)
    print(f"\nDone! Saved {len(res_df)} poses in {POSES_DIR}/ and scores in {SCORES_CSV}.")


if __name__ == "__main__":
    main()