import os
import shutil
import subprocess
import time
import urllib.request
import gemmi
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy
from vina import Vina

# Input paths
PHASE2_CSV = "data/phase2_filtered/filtered_candidates.csv"
SEEDS_CSV = "data/seeds/top10_candidates.csv"

# Structure paths
STRUCT_DIR = "data/structures"
PDB_7ALV = os.path.join(STRUCT_DIR, "7ALV.pdb")
REC_7ALV_PDB = os.path.join(STRUCT_DIR, "7ALV_chainA.pdb")
REC_7ALV_PDBQT = os.path.join(STRUCT_DIR, "7ALV_chainA.pdbqt")

CIF_8RI2 = os.path.join(STRUCT_DIR, "8RI2.cif")
REC_8RI2_PDB = os.path.join(STRUCT_DIR, "8RI2_chainA.pdb")
REC_8RI2_PDBQT = os.path.join(STRUCT_DIR, "8RI2_chainA.pdbqt")

# Output paths
OUT_DIR = "data/phase3_docking"
POSES_7ALV_DIR = os.path.join(OUT_DIR, "poses_7ALV")
POSES_8RI2_DIR = os.path.join(OUT_DIR, "poses_8RI2")
TOP10_COMPLEX_DIR = os.path.join(OUT_DIR, "top10_complexes")
OUT_CSV = os.path.join(OUT_DIR, "phase3_ensemble_results.csv")
SEED_BENCHMARK_CSV = os.path.join(OUT_DIR, "seed_ensemble_benchmarks.csv")

# Docking parameters
GO_CANDIDATES = [2, 3, 6, 7, 10]
BOX_SIZE = [20.0, 20.0, 20.0]
EXHAUSTIVENESS = 12
N_POSES = 5
SEED = 42

POLAR_ELEMENTS = {"N", "O", "S"}

def ensure_file(path: str, url: str) -> None:
    """Download a structure file from RCSB PDB if not already present."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, path)

def prepare_receptor_from_cif_or_pdb(
    struct_path: str,
    ligand_resname: str,
    out_receptor_pdb: str,
    out_receptor_pdbqt: str,
) -> list[float]:
    """
    Use gemmi to extract Chain A polymer atoms (primary altloc, no H/waters/ligands),
    compute the co-crystallized ligand centroid, and prepare a pH 7.4 PDBQT via OpenBabel.
    """
    st = gemmi.read_structure(struct_path)
    st.remove_alternative_conformations()
    model = st[0]

    # Compute co-crystallized ligand centroid (heavy atoms only)
    lig_coords = []
    for chain in model:
        for res in chain:
            if res.name.strip() == ligand_resname:
                for atom in res:
                    if atom.element.name != "H":
                        lig_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
        if lig_coords:
            break

    if not lig_coords:
        raise ValueError(f"Ligand '{ligand_resname}' not found in {struct_path}.")
    center = np.mean(lig_coords, axis=0).round(3).tolist()

    # Extract Chain A polymer only (excludes waters, ADP, inhibitor, ions)
    if not os.path.exists(out_receptor_pdb):
        os.makedirs(os.path.dirname(out_receptor_pdb), exist_ok=True)
        out_st = gemmi.Structure()
        out_model = gemmi.Model("1")
        out_chain = gemmi.Chain("A")
        for chain in model:
            if chain.name == "A":
                for res in chain.get_polymer():
                    out_chain.add_residue(res)
                break
        if len(out_chain) == 0:
            raise ValueError(f"Chain A polymer not found in {struct_path}.")
        out_model.add_chain(out_chain)
        out_st.add_model(out_model)
        out_st.remove_hydrogens()
        out_st.write_pdb(out_receptor_pdb)

    # Convert receptor PDB to PDBQT with OpenBabel (pH 7.4 polar hydrogens)
    if not os.path.exists(out_receptor_pdbqt):
        if shutil.which("obabel") is None:
            raise RuntimeError("OpenBabel ('obabel') not found on PATH.")
        print(f"Preparing {out_receptor_pdbqt} with OpenBabel (pH 7.4)...")
        cmd = [
            "obabel", "-ipdb", out_receptor_pdb,
            "-opdbqt", "-O", out_receptor_pdbqt,
            "-xr", "-p", "7.4",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return center

def normalize_element(raw: str, atom_name: str = "") -> str:
    raw = raw.strip().upper()
    mapping = {"NA": "N", "OA": "O", "SA": "S", "A": "C", "HD": "H"}
    if raw in mapping:
        return mapping[raw]
    if raw in {"C", "N", "O", "S", "H", "CL", "BR", "F", "I", "P"}:
        return raw
    cleaned = "".join(c for c in atom_name.strip() if c.isalpha()).upper()
    return cleaned[:1] if cleaned else "C"

def load_protein_heavy_atoms(receptor_pdb: str):
    """Load heavy atoms and raw PDB lines from a cleaned Chain A PDB file."""
    atoms = []
    lines = []
    with open(receptor_pdb, "r") as f:
        for line in f:
            if line.startswith("ATOM"):
                elem = normalize_element(line[76:78], line[12:16])
                if elem == "H":
                    continue
                lines.append(line)
                resname = line[17:20].strip()
                resnum = line[22:26].strip()
                atoms.append({
                    "res_id": f"{resname}{resnum}",
                    "elem": elem,
                    "xyz": np.array([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]),
                })
    return atoms, lines

def parse_pdbqt_first_pose(pdbqt_path: str):
    """Extract heavy atoms and PDB lines from MODEL 1 of a Vina PDBQT file."""
    atoms = []
    pdb_lines = []
    with open(pdbqt_path, "r") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM", "HETATM")):
                raw_type = line[77:79] if len(line) >= 79 else line[12:16]
                elem = normalize_element(raw_type, line[12:16])
                if elem == "H":
                    continue
                atoms.append({
                    "elem": elem,
                    "xyz": np.array([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]),
                })
                pdb_lines.append(f"HETATM{line[6:54]}  1.00  0.00          {elem:>2s}\n")
    return atoms, pdb_lines

def detect_polar_contacts(prot_atoms, lig_atoms, cutoff: float = 3.5) -> set[str]:
    """Return protein residue IDs forming polar contacts (<= cutoff A) with the ligand."""
    prot_polar = [a for a in prot_atoms if a["elem"] in POLAR_ELEMENTS]
    lig_polar = [a for a in lig_atoms if a["elem"] in POLAR_ELEMENTS]
    if not prot_polar or not lig_polar:
        return set()

    dists = cdist(
        np.vstack([a["xyz"] for a in lig_polar]),
        np.vstack([a["xyz"] for a in prot_polar]),
    )
    hit_cols = np.where(dists <= cutoff)[1]
    return {prot_polar[j]["res_id"] for j in hit_cols}

def smiles_to_pdbqt_string(smiles: str) -> tuple[str, int]:
    """Generate a 3D conformer with RDKit and convert it to PDBQT via Meeko."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    n_heavy = mol.GetNumHeavyAtoms()

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=SEED)
    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)

    preparator = MoleculePreparation()
    mol_setups = preparator.prepare(mol_h)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko conversion failed: {err}")
    return pdbqt_str, n_heavy

def dock_single(vina_engine: Vina, lig_pdbqt: str, out_pose: str) -> float:
    """Dock a prepared PDBQT ligand string and save top poses."""
    vina_engine.set_ligand_from_string(lig_pdbqt)
    vina_engine.dock(exhaustiveness=EXHAUSTIVENESS, n_poses=N_POSES)
    best_affinity = float(vina_engine.energies(n_poses=1)[0][0])
    vina_engine.write_poses(out_pose, n_poses=N_POSES, overwrite=True)
    return best_affinity

def save_complex_pdb(prot_lines: list[str], lig_pdb_lines: list[str], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(prot_lines)
        f.write("TER\n")
        f.writelines(lig_pdb_lines)
        f.write("END\n")

def main() -> None:
    if not os.path.exists(PHASE2_CSV):
        raise FileNotFoundError(f"Missing Phase 2 output: {PHASE2_CSV}")

    t0 = time.time()
    os.makedirs(POSES_7ALV_DIR, exist_ok=True)
    os.makedirs(POSES_8RI2_DIR, exist_ok=True)

    # 1. Ensure both crystal structures are downloaded and prepared
    ensure_file(PDB_7ALV, "https://files.rcsb.org/download/7ALV.pdb")
    ensure_file(CIF_8RI2, "https://files.rcsb.org/download/8RI2.cif")

    center_7alv = prepare_receptor_from_cif_or_pdb(PDB_7ALV, "RM5", REC_7ALV_PDB, REC_7ALV_PDBQT)
    center_8ri2 = prepare_receptor_from_cif_or_pdb(CIF_8RI2, "A1H02", REC_8RI2_PDB, REC_8RI2_PDBQT)

    print(f"7ALV (RM5 pocket)   box center: {center_7alv}, size: {BOX_SIZE}")
    print(f"8RI2 (A1H02 pocket) box center: {center_8ri2}, size: {BOX_SIZE}")

    prot_7alv, prot_7alv_lines = load_protein_heavy_atoms(REC_7ALV_PDB)
    prot_8ri2, prot_8ri2_lines = load_protein_heavy_atoms(REC_8RI2_PDB)

    # 2. Initialize both Vina docking engines
    v_7alv = Vina(sf_name="vina", seed=SEED, verbosity=0)
    v_7alv.set_receptor(REC_7ALV_PDBQT)
    v_7alv.compute_vina_maps(center=center_7alv, box_size=BOX_SIZE)

    v_8ri2 = Vina(sf_name="vina", seed=SEED, verbosity=0)
    v_8ri2.set_receptor(REC_8RI2_PDBQT)
    v_8ri2.compute_vina_maps(center=center_8ri2, box_size=BOX_SIZE)

    # 3. Benchmark the 5 parent GO seeds at the exact same exhaustiveness
    print(f"\n=== STEP 1: BENCHMARKING 5 PARENT SEEDS (exhaustiveness={EXHAUSTIVENESS}) ===")
    seeds_df = pd.read_csv(SEEDS_CSV)
    seed_scores = {}
    seed_rows = []
    for cid in GO_CANDIDATES:
        seed_label = f"Candidate #{cid}"
        smi = str(seeds_df.iloc[cid - 1]["smiles"])
        lig_pdbqt, n_heavy = smiles_to_pdbqt_string(smi)

        pose_7 = os.path.join(POSES_7ALV_DIR, f"seed_{cid}.pdbqt")
        pose_8 = os.path.join(POSES_8RI2_DIR, f"seed_{cid}.pdbqt")
        aff_7 = dock_single(v_7alv, lig_pdbqt, pose_7)
        aff_8 = dock_single(v_8ri2, lig_pdbqt, pose_8)
        mean_aff = 0.5 * (aff_7 + aff_8)

        seed_scores[seed_label] = (aff_7, aff_8, mean_aff)
        seed_rows.append({
            "seed_id": seed_label,
            "smiles": smi,
            "n_heavy": n_heavy,
            "vina_7alv": round(aff_7, 3),
            "vina_8ri2": round(aff_8, 3),
            "vina_mean": round(mean_aff, 3),
        })
        print(f"  {seed_label:13s} | 7ALV = {aff_7:6.2f} | 8RI2 = {aff_8:6.2f} | Mean = {mean_aff:6.2f} kcal/mol")

    pd.DataFrame(seed_rows).to_csv(SEED_BENCHMARK_CSV, index=False)

    # 4. Ensemble dock all Phase 2 survivors
    cand_df = pd.read_csv(PHASE2_CSV)
    n_total = len(cand_df)
    print(f"\n=== STEP 2: ENSEMBLE DOCKING {n_total} PHASE 2 SURVIVORS ===")

    results = []
    for idx, row in cand_df.iterrows():
        gid = str(row["grown_id"])
        seed_label = str(row["seed_id"])
        smi = str(row["smiles"])

        pose_7 = os.path.join(POSES_7ALV_DIR, f"{gid}.pdbqt")
        pose_8 = os.path.join(POSES_8RI2_DIR, f"{gid}.pdbqt")

        try:
            lig_pdbqt, n_heavy = smiles_to_pdbqt_string(smi)
            aff_7 = dock_single(v_7alv, lig_pdbqt, pose_7)
            aff_8 = dock_single(v_8ri2, lig_pdbqt, pose_8)
            mean_aff = 0.5 * (aff_7 + aff_8)

            # Affinity gain vs parent seed (negative = stronger binding than seed)
            s7, s8, smean = seed_scores[seed_label]
            ddg_7 = aff_7 - s7
            ddg_8 = aff_8 - s8
            ddg_mean = mean_aff - smean

            # Detect polar contacts & ARG578 conservation in both conformations
            lig_atoms_7, _ = parse_pdbqt_first_pose(pose_7)
            lig_atoms_8, _ = parse_pdbqt_first_pose(pose_8)
            polar_7 = detect_polar_contacts(prot_7alv, lig_atoms_7)
            polar_8 = detect_polar_contacts(prot_8ri2, lig_atoms_8)

            arg578_7 = "ARG578" in polar_7
            arg578_8 = "ARG578" in polar_8
            arg578_both = arg578_7 and arg578_8

            # Composite Phase 3 ranking score (0 to 1, higher is better)
            # Rewards strong ensemble affinity (-10 kcal/mol -> 1.0), gain over seed,
            # ARG578 conservation in both pockets, and Phase 2 CNS/ADMET score.
            aff_norm = float(np.clip((-mean_aff - 6.0) / 4.0, 0.0, 1.0))
            ddg_norm = float(np.clip((-ddg_mean) / 3.0, 0.0, 1.0))
            arg_score = 1.0 if arg578_both else (0.5 if (arg578_7 or arg578_8) else 0.0)
            p2_score = float(row["phase2_score"])

            phase3_score = round(
                0.40 * aff_norm
                + 0.20 * ddg_norm
                + 0.20 * arg_score
                + 0.20 * p2_score,
                4,
            )

            out_row = row.to_dict()
            out_row.update({
                "n_heavy": n_heavy,
                "vina_7alv": round(aff_7, 3),
                "vina_8ri2": round(aff_8, 3),
                "vina_mean": round(mean_aff, 3),
                "ddg_7alv": round(ddg_7, 3),
                "ddg_8ri2": round(ddg_8, 3),
                "ddg_mean": round(ddg_mean, 3),
                "le_mean": round(-mean_aff / max(n_heavy, 1), 3),
                "arg578_7alv": arg578_7,
                "arg578_8ri2": arg578_8,
                "arg578_both": arg578_both,
                "polar_res_7alv": ", ".join(sorted(polar_7)),
                "polar_res_8ri2": ", ".join(sorted(polar_8)),
                "phase3_score": phase3_score,
            })
            results.append(out_row)

            if (idx + 1) % 10 == 0 or (idx + 1) == n_total:
                elapsed = time.time() - t0
                print(
                    f"  [{idx + 1:2d}/{n_total}] {gid:38s} | "
                    f"7ALV={aff_7:6.2f} 8RI2={aff_8:6.2f} (ddG={ddg_mean:+5.2f}) "
                    f"| ARG578: {int(arg578_7)}/{int(arg578_8)} | {elapsed:.0f}s"
                )
        except Exception as exc:
            print(f"  [ERROR] {gid}: {exc}")

    res_df = pd.DataFrame(results).sort_values("phase3_score", ascending=False).reset_index(drop=True)
    res_df.to_csv(OUT_CSV, index=False)

    # 5. Export PDB complexes for the Top 10 ensemble leads (for ChimeraX / PyMOL inspection)
    os.makedirs(TOP10_COMPLEX_DIR, exist_ok=True)
    for rank, (_, r) in enumerate(res_df.head(10).iterrows(), start=1):
        gid = r["grown_id"]
        _, lig_lines_7 = parse_pdbqt_first_pose(os.path.join(POSES_7ALV_DIR, f"{gid}.pdbqt"))
        _, lig_lines_8 = parse_pdbqt_first_pose(os.path.join(POSES_8RI2_DIR, f"{gid}.pdbqt"))
        save_complex_pdb(
            prot_7alv_lines, lig_lines_7,
            os.path.join(TOP10_COMPLEX_DIR, f"rank{rank:02d}_7ALV_{gid}.pdb"),
        )
        save_complex_pdb(
            prot_8ri2_lines, lig_lines_8,
            os.path.join(TOP10_COMPLEX_DIR, f"rank{rank:02d}_8RI2_{gid}.pdb"),
        )

    print(f"\n=== PHASE 3 COMPLETE ({time.time() - t0:.1f}s) ===")
    print(f"Saved ensemble table : {OUT_CSV}")
    print(f"Saved Top 10 PDBs    : {TOP10_COMPLEX_DIR}/")
    print(
        f"Candidates gaining >= 1.5 kcal/mol over parent seed : "
        f"{int((res_df['ddg_mean'] <= -1.5).sum())}/{len(res_df)}"
    )
    print(
        f"Candidates preserving ARG578 in BOTH 7ALV & 8RI2   : "
        f"{int(res_df['arg578_both'].sum())}/{len(res_df)}"
    )

    cols = [
        "grown_id", "vina_7alv", "vina_8ri2", "vina_mean",
        "ddg_mean", "le_mean", "arg578_both", "bbb_prob", "phase3_score",
    ]
    print("\n--- Top 15 Ensemble Leads ---")
    print(res_df[cols].head(15).to_string(index=False))

if __name__ == "__main__":
    main()