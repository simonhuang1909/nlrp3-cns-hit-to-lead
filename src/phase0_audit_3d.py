import os
import urllib.request
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

PDB_PATH = "data/structures/7ALV.pdb"
POSES_DIR = "data/seeds/poses"
OUT_CSV = "data/phase0_audit/phase0_interactions.csv"
COMPLEX_DIR = "data/phase0_audit/complexes"

#Brenk Alert excludes candidate 9
CLEAN_CANDIDATES = [1, 2, 3, 4, 5, 6, 7, 8, 10]

POLAR_ELEMENTS = {"N", "O", "S"}
HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO", "TYR"}

def ensure_pdb(path: str = PDB_PATH) -> None:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://files.rcsb.org/download/7ALV.pdb"
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, path)

def normalize_element(raw: str, atom_name: str = "") -> str:
    raw = raw.strip().upper()
    if raw in {"NA", "N"}:
        return "N"
    if raw in {"OA", "O"}:
        return "O"
    if raw in {"SA", "S"}:
        return "S"
    if raw in {"A", "C"}:
        return "C"
    if raw in {"HD", "H"}:
        return "H"
    if raw in {"CL", "BR", "F", "I", "P"}:
        return raw
    cleaned = "".join([c for c in atom_name.strip() if c.isalpha()]).upper()
    return cleaned[:1] if cleaned else "C"

def parse_7alv(pdb_path: str):
    """Extract the heavy atoms of the protein (Chain A) and of the RM5 ligand"""
    prot_atoms = []
    rm5_atoms = []
    prot_lines = []

    with open(pdb_path, "r") as f:
        for line in f:
            rec = line[:6].strip()
            chain = line[21:22].strip()
            resname = line[17:20].strip()
            if rec == "ATOM" and chain == "A":
                elem = normalize_element(line[76:78], line[12:16])
                if elem == "H":
                    continue
                prot_lines.append(line)
                prot_atoms.append({
                    "res_id": f"{resname}{line[22:26].strip()}",
                    "resname": resname,
                    "atom_name": line[12:16].strip(),
                    "elem": elem,
                    "xyz": np.array([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]),
                })
            elif rec == "HETATM" and chain == "A" and resname == "RM5":
                elem = normalize_element(line[76:78], line[12:16])
                if elem == "H":
                    continue
                rm5_atoms.append({
                    "idx": len(rm5_atoms) + 1,
                    "atom_name": line[12:16].strip(),
                    "elem": elem,
                    "xyz": np.array([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]),
                })
                
    return prot_atoms, rm5_atoms, prot_lines

def parse_pdbqt_first_pose(pdbqt_path: str):
    """Reads only the best pose (MODEL 1) of a Vina PDBQT file"""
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
                    "idx": len(atoms) + 1,
                    "atom_name": line[12:16].strip(),
                    "elem": elem,
                    "xyz": np.array([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]),
                })
                pdb_line = f"HETATM{line[6:54]}  1.00  0.00          {elem:>2s}\n"
                pdb_lines.append(pdb_line)

    return atoms, pdb_lines

def analyze_interactions(prot_atoms, lig_atoms):
    """Detects polar contacts (<= 3.5 A) and hydrophobic bonds (<= 4.0 A)"""
    prot_xyz = np.vstack([a["xyz"] for a in prot_atoms])
    lig_xyz = np.vstack([a["xyz"] for a in lig_atoms])
    dists = cdist(lig_xyz, prot_xyz)

    polar_residues = set()
    hydrophobic_residues = set()

    for i, la in enumerate(lig_atoms):
        for j, pa in enumerate(prot_atoms):
            d = dists[i, j]
            if d <= 3.5 and la["elem"] in POLAR_ELEMENTS and pa["elem"] in POLAR_ELEMENTS:
                polar_residues.add(pa["res_id"])
            elif d <= 4.0 and la["elem"] == "C" and pa["elem"] == "C" and pa["resname"] in HYDROPHOBIC_RES:
                hydrophobic_residues.add(pa["res_id"])

    return polar_residues, hydrophobic_residues

def find_exit_vector(lig_atoms, rm5_atoms):
    """Identify the atom in the fragment that best points towards the area
    of RM5 not yet occupied by the fragment (target for growing fragment)."""
    lig_xyz = np.vstack([a["xyz"] for a in lig_atoms])
    rm5_xyz = np.vstack([a["xyz"] for a in rm5_atoms])

    d_rm5_to_lig = cdist(rm5_xyz, lig_xyz).min(axis=1)
    unoccupied_rm5 = rm5_xyz[d_rm5_to_lig > 2.5]

    if len(unoccupied_rm5) == 0:
        return "None (full overlap)", 0.0, 0

    target_center = unoccupied_rm5.mean(axis=0)
    dists_to_target = np.linalg.norm(lig_xyz - target_center, axis=1)
    best_i = int(np.argmin(dists_to_target))
    best_atom = lig_atoms[best_i]

    return (
        f"{best_atom['atom_name']} (#{best_atom['idx']}, {best_atom['elem']})",
        round(float(dists_to_target[best_i]), 2),
        int(len(unoccupied_rm5)),
    )

def save_complex_pdb(prot_lines, lig_pdb_lines, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(prot_lines)
        f.write("TER\n")
        f.writelines(lig_pdb_lines)
        f.write("END\n")

def main():
    ensure_pdb()
    prot_atoms, rm5_atoms, prot_lines = parse_7alv(PDB_PATH)
    rm5_polar, rm5_hydro = analyze_interactions(prot_atoms, rm5_atoms)
    rm5_all = rm5_polar | rm5_hydro

    print(f"7ALV Reference (RM5) — {len(rm5_atoms)} heavy atoms")
    print(f"  Polar contacts (<=3.5 A)      : {sorted(rm5_polar)}")
    print(f"  Hydrophobic contacts (<=4.0 A): {sorted(rm5_hydro)}\n")

    rows = []
    for cid in CLEAN_CANDIDATES:
        pose_path = os.path.join(POSES_DIR, f"candidate_{cid}.pdbqt")
        if not os.path.exists(pose_path):
            print(f"[SKIP] Missing {pose_path}")
            continue

        lig_atoms, lig_pdb_lines = parse_pdbqt_first_pose(pose_path)
        polar_res, hydro_res = analyze_interactions(prot_atoms, lig_atoms)
        shared_polar = polar_res & rm5_polar
        shared_all = (polar_res | hydro_res) & rm5_all
        exit_atom, dist_subpocket, n_empty_rm5 = find_exit_vector(lig_atoms, rm5_atoms)

        save_complex_pdb(
            prot_lines,
            lig_pdb_lines,
            os.path.join(COMPLEX_DIR, f"7ALV_candidate_{cid}.pdb"),
        )

        verdict = "GO" if (len(polar_res) >= 2 and len(shared_all) >= 4) else "CHECK"
        if len(polar_res) == 0:
            verdict = "NO-GO"

        rows.append({
            "candidate": f"Candidate #{cid}",
            "n_heavy": len(lig_atoms),
            "n_polar": len(polar_res),
            "n_shared_rm5_polar": len(shared_polar),
            "n_hydrophobic": len(hydro_res),
            "rm5_overlap_pct": round(100.0 * len(shared_all) / max(len(rm5_all), 1), 1),
            "exit_vector_atom": exit_atom,
            "dist_to_empty_subpocket_A": dist_subpocket,
            "unoccupied_rm5_atoms": n_empty_rm5,
            "polar_residues": ", ".join(sorted(polar_res)),
            "verdict": verdict,
        })

    df = pd.DataFrame(rows)

    print("=== PHASE 0: 3D ANCHORING & EXIT VECTOR AUDIT ===")
    cols = [
        "candidate", "n_heavy", "n_polar", "n_shared_rm5_polar",
        "rm5_overlap_pct", "exit_vector_atom", "verdict"
    ]
    if not df.empty:
        os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
        df.to_csv(OUT_CSV, index=False)
        print(df[cols].to_string(index=False))
        print(f"\nSaved table     : {OUT_CSV}")
        print(f"Saved complexes : {COMPLEX_DIR}/")
    else:
        print("No candidate poses found. Place candidate_*.pdbqt in data/seeds/poses/.")


if __name__ == "__main__":
    main()