import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors

PDB_PATH = "data/structures/7ALV.pdb"
SEEDS_CSV = "data/seeds/top10_candidates.csv"
POSES_DIR = "data/seeds/poses"
OUT_CSV = "data/phase1_grown/grown_candidates.csv"

# 1-based candidate IDs that passed Phase 0 with a GO verdict
GO_CANDIDATES = [2, 3, 6, 7, 10]

# Target lead-like pre-filter (strict CNS/ADMET filtering happens in Phase 2)
MW_MIN, MW_MAX = 310.0, 430.0
TPSA_MAX = 85.0
LOGP_MIN, LOGP_MAX = 0.5, 4.5
TOP_EXIT_VECTORS = 2

# Curated CNS-friendly R-groups (attachment point marked with [*])
R_GROUPS = {
    # Sp3-rich & fluorinated aliphatic / cyclic (0 A^2 TPSA — ideal for #2, #3, #6)
    "cyclopropyl": "[*]C1CC1",
    "1_methylcyclopropyl": "[*]C1(C)CC1",
    "cyclobutyl": "[*]C1CCC1",
    "3_3_difluorocyclobutyl": "[*]C1CC(F)(F)C1",
    "cyclopentyl": "[*]C1CCCC1",
    "cyclohexyl": "[*]C1CCCCC1",
    "4_4_difluorocyclohexyl": "[*]C1CCC(F)(F)CC1",
    "4_methylcyclohexyl": "[*]C1CCC(C)CC1",
    "bicyclo_1_1_1_pentyl": "[*]C12CC(C1)C2",
    "spiro_3_3_heptyl": "[*]C1CC2(C1)CCC2",
    "isobutyl": "[*]CC(C)C",
    "neopentyl": "[*]CC(C)(C)C",
    "trifluoromethyl": "[*]C(F)(F)F",
    "2_2_2_trifluoroethyl": "[*]CC(F)(F)F",
    "3_3_3_trifluoropropyl": "[*]CCC(F)(F)F",
    "cyclohexylmethyl": "[*]CC1CCCCC1",
    "cyclobutylmethyl": "[*]CC1CCC1",
    "cyclopropylmethyl": "[*]CC1CC1",
    # Compact aryl & fluorinated aryl (0 A^2 TPSA — good for pi-stacking with PHE575/TYR632)
    "phenyl": "[*]c1ccccc1",
    "4_fluorophenyl": "[*]c1ccc(F)cc1",
    "3_fluorophenyl": "[*]c1cccc(F)c1",
    "2_fluorophenyl": "[*]c1ccccc1F",
    "3_5_difluorophenyl": "[*]c1cc(F)cc(F)c1",
    "2_4_difluorophenyl": "[*]c1ccc(F)cc1F",
    "4_chlorophenyl": "[*]c1ccc(Cl)cc1",
    "3_chlorophenyl": "[*]c1cccc(Cl)c1",
    "4_methylphenyl": "[*]c1ccc(C)cc1",
    "4_cf3_phenyl": "[*]c1ccc(C(F)(F)F)cc1",
    "3_cf3_phenyl": "[*]c1cccc(C(F)(F)F)c1",
    # Compact oxygen-containing / sp3 heterocycles (~9-12 A^2 TPSA)
    "oxetan_3_yl": "[*]C1COC1",
    "thf_3_yl": "[*]C1CCOC1",
    "thp_4_yl": "[*]C1CCOCC1",
    "4_methoxyphenyl": "[*]c1ccc(OC)cc1",
    "4_ocf3_phenyl": "[*]c1ccc(OC(F)(F)F)cc1",
    "morpholin_4_yl": "[*]N1CCOCC1",
    "4_fluoropiperidin_1_yl": "[*]N1CCC(F)CC1",
    "4_4_difluoropiperidin_1_yl": "[*]N1CCC(F)(F)CC1",
    # Compact heteroaryls (~13-18 A^2 TPSA — best suited for #7 and #10)
    "pyridin_2_yl": "[*]c1ccccn1",
    "pyridin_3_yl": "[*]c1cccnc1",
    "pyridin_4_yl": "[*]c1ccncc1",
    "2_fluoropyridin_4_yl": "[*]c1ccnc(F)c1",
    "1_methylpyrazol_4_yl": "[*]c1cn(C)nc1",
}

# Short linkers connecting seed carbon to R-group
LINKERS = {
    "direct": "",
    "methylene": "C",
    "ether": "O",
}

def parse_rm5_coords(pdb_path: str) -> np.ndarray:
    """Extract heavy-atom 3D coordinates of co-crystallized RM5 in Chain A."""
    coords = []
    with open(pdb_path, "r") as f:
        for line in f:
            if line[:6].strip() == "HETATM" and line[21:22].strip() == "A" and line[17:20].strip() == "RM5":
                elem = line[76:78].strip().upper()
                if elem != "H":
                    coords.append([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ])
    return np.array(coords)

def pdbqt_first_pose_to_rdkit_mol(pdbqt_path: str, ref_smiles: str) -> Chem.Mol:
    """Load MODEL 1 from a Vina PDBQT file and map bond orders from the reference SMILES."""
    pdb_lines = []
    with open(pdbqt_path, "r") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM", "HETATM")):
                raw_type = line[77:79].strip().upper() if len(line) >= 79 else ""
                elem_map = {"NA": "N", "OA": "O", "SA": "S", "A": "C", "HD": "H"}
                elem = elem_map.get(raw_type, raw_type)
                if not elem:
                    elem = "".join(c for c in line[12:16] if c.isalpha())[:1].upper()
                if elem == "H":
                    continue
                pdb_lines.append(f"HETATM{line[6:54]}  1.00  0.00          {elem:>2s}\n")
    pdb_lines.append("END\n")

    docked_mol = Chem.MolFromPDBBlock("".join(pdb_lines), sanitize=False, removeHs=True)
    ref_mol = Chem.MolFromSmiles(ref_smiles)
    if docked_mol is None or ref_mol is None:
        raise ValueError(f"Failed to parse docked pose or reference SMILES for {pdbqt_path}")

    # Transfer exact bond orders, aromaticity, and valences from the reference SMILES
    mapped_mol = AllChem.AssignBondOrdersFromTemplate(ref_mol, docked_mol)
    Chem.SanitizeMol(mapped_mol)
    return mapped_mol

def select_3d_exit_vectors(mapped_mol: Chem.Mol, rm5_xyz: np.ndarray, top_k: int = TOP_EXIT_VECTORS):
    """
    Find the top-k chemically substitutable carbon atoms (C-H) in the docked seed
    that point most directly toward the unoccupied RM5 subpocket.
    """
    conf = mapped_mol.GetConformer()
    lig_xyz = np.array([list(conf.GetAtomPosition(i)) for i in range(mapped_mol.GetNumAtoms())])

    # Identify RM5 atoms > 2.5 A away from the seed (= unoccupied subpocket)
    d_rm5_to_lig = cdist(rm5_xyz, lig_xyz).min(axis=1)
    unoccupied_rm5 = rm5_xyz[d_rm5_to_lig > 2.5]
    target_center = unoccupied_rm5.mean(axis=0) if len(unoccupied_rm5) > 0 else rm5_xyz.mean(axis=0)

    candidates = []
    for atom in mapped_mol.GetAtoms():
        idx = atom.GetIdx()
        # Restrict growth to substitutable carbon atoms (preserves polar H-bond anchors)
        if atom.GetAtomicNum() != 6:
            continue
        if atom.GetTotalNumHs() < 1:
            continue
        # Avoid substituting the alpha-carbon of a nitrile (-CH2-C#N) to prevent reactive motifs
        is_alpha_nitrile = any(
            nbr.GetAtomicNum() == 6 and any(
                b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(nbr).GetAtomicNum() == 7
                for b in nbr.GetBonds()
            )
            for nbr in atom.GetNeighbors()
        )
        if is_alpha_nitrile:
            continue

        dist = float(np.linalg.norm(lig_xyz[idx] - target_center))
        env = "aromatic_C" if atom.GetIsAromatic() else ("ring_sp3_C" if atom.IsInRing() else "aliphatic_C")
        candidates.append((idx, dist, env))

    candidates.sort(key=lambda x: x[1])
    return candidates[:top_k]

def attach_r_group(seed_mol: Chem.Mol, exit_atom_idx: int, r_smiles: str, linker_smarts: str) -> str | None:
    """Attach an R-group (marked with [*]) to exit_atom_idx via an optional short linker."""
    r_mol = Chem.MolFromSmiles(r_smiles)
    if r_mol is None:
        return None

    # Find dummy atom [*] in R-group and its neighbor
    dummy_idx = None
    r_attach_idx = None
    for atom in r_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            dummy_idx = atom.GetIdx()
            neighbors = atom.GetNeighbors()
            if len(neighbors) != 1:
                return None
            r_attach_idx = neighbors[0].GetIdx()
            break
    if dummy_idx is None:
        return None

    # Avoid unstable O-N or O-O bonds when using an ether linker
    if linker_smarts == "O" and r_mol.GetAtomWithIdx(r_attach_idx).GetAtomicNum() in {7, 8}:
        return None

    # Remove dummy atom from R-group
    rw_r = Chem.RWMol(r_mol)
    rw_r.RemoveAtom(dummy_idx)
    if r_attach_idx > dummy_idx:
        r_attach_idx -= 1
    clean_r = rw_r.GetMol()

    # Combine seed + optional linker + R-group
    rw_seed = Chem.RWMol(Chem.RemoveHs(seed_mol))
    seed_n = rw_seed.GetNumAtoms()

    if linker_smarts == "":
        combined = Chem.RWMol(Chem.CombineMols(rw_seed, clean_r))
        combined.AddBond(exit_atom_idx, seed_n + r_attach_idx, Chem.BondType.SINGLE)
    else:
        linker_atom_num = 6 if linker_smarts == "C" else 8
        linker_idx = rw_seed.AddAtom(Chem.Atom(linker_atom_num))
        rw_seed.AddBond(exit_atom_idx, linker_idx, Chem.BondType.SINGLE)
        combined = Chem.RWMol(Chem.CombineMols(rw_seed, clean_r))
        combined.AddBond(linker_idx, (seed_n + 1) + r_attach_idx, Chem.BondType.SINGLE)

    try:
        mol = combined.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    except Exception:
        return None

def compute_basic_props(smiles: str) -> dict | None:
    """Compute core physicochemical descriptors for lead-like pre-filtering."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    if not (MW_MIN <= mw <= MW_MAX and TPSA_MAX >= tpsa and LOGP_MIN <= logp <= LOGP_MAX):
        return None
    
    return {
        "mw": round(mw, 2),
        "logp": round(logp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "fsp3": round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
        "qed": round(QED.qed(mol), 3),
    }

def main() -> None:
    rm5_xyz = parse_rm5_coords(PDB_PATH)
    seeds_df = pd.read_csv(SEEDS_CSV)

    seen_smiles = set()
    rows = []

    print("=== PHASE 1: 3D-GUIDED FRAGMENT GROWING ===")
    for cid in GO_CANDIDATES:
        seed_smi = str(seeds_df.iloc[cid - 1]["smiles"])
        pose_path = os.path.join(POSES_DIR, f"candidate_{cid}.pdbqt")

        mapped_mol = pdbqt_first_pose_to_rdkit_mol(pose_path, seed_smi)
        exit_vectors = select_3d_exit_vectors(mapped_mol, rm5_xyz, top_k=TOP_EXIT_VECTORS)

        seed_count = 0
        for atom_idx, dist_a, env in exit_vectors:
            for linker_name, linker_smarts in LINKERS.items():
                for r_name, r_smi in R_GROUPS.items():
                    grown_smi = attach_r_group(mapped_mol, atom_idx, r_smi, linker_smarts)
                    if grown_smi is None or grown_smi in seen_smiles:
                        continue
                    props = compute_basic_props(grown_smi)
                    if props is None:
                        continue

                    seen_smiles.add(grown_smi)
                    seed_count += 1
                    rows.append({
                        "grown_id": f"C{cid}_A{atom_idx}_{linker_name[:3]}_{r_name}",
                        "seed_id": f"Candidate #{cid}",
                        "seed_smiles": seed_smi,
                        "exit_atom_idx": atom_idx,
                        "exit_atom_env": env,
                        "exit_dist_to_subpocket_A": round(dist_a, 2),
                        "linker": linker_name,
                        "r_group": r_name,
                        "smiles": grown_smi,
                        **props,
                    })

        ev_str = ", ".join([f"C#{idx} ({env}, {d:.2f}A)" for idx, d, env in exit_vectors])
        print(f"  Candidate #{cid:2d} | Exit vectors: {ev_str} -> {seed_count:3d} lead-like analogues")

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    print(f"\nTotal unique lead-like analogues generated: {len(out_df)}")
    if not out_df.empty:
        strict_cns = out_df[
            (out_df["mw"].between(320, 420))
            & (out_df["logp"].between(1.5, 3.5))
            & (out_df["tpsa"] <= 80.0)
            & (out_df["hbd"] <= 2)
        ]
        print(f"Already inside strict CNS box (MW 320-420, LogP 1.5-3.5, TPSA<=80): {len(strict_cns)}")
        print(f"Saved -> {OUT_CSV}")

if __name__ == "__main__":
    main()