# In Silico Hit-to-Lead Optimization of a Novel 1,2,4-Triazine NLRP3 Inflammasome Inhibitor

An end-to-end fragment-growing and computational medicinal chemistry pipeline targeting the **NLRP3 NACHT domain allosteric pocket (PDB: `7ALV`)**. This project builds directly upon our previous *de novo* fragment-generation study ([`nlrp3-cns-generation`](https://github.com/simonhuang1909/nlrp3-cns-generation/)), which generated **10 CNS-oriented fragment candidates** — **9 of which passed PAINS and Brenk medicinal chemistry filters** (Candidate #9 excluded due to a Brenk structural alert).

Starting from these 9 clean fragment seeds, this workflow performs 3D anchoring and exit-vector auditing, fragment growing, physicochemical/ADMET prioritization, docking, retrosynthetic screening, triplicate explicit-solvent molecular dynamics (150 ns cumulative), and literature-anchored synthetic route validation. It culminates in **`C10_A3_met_4_4_difluoropiperidin_1_yl`** — an `(R)`-configured 3,5,6-trisubstituted **1,2,4-triazine** derived from **Candidate #10** — exhibiting high drug-likeness (`QED = 0.887`), persistent **`ARG578`** engagement (`99.5 ± 0.8%` H-bond occupancy across 3 × 50 ns MD; ligand RMSD `2.01 ± 0.23 Å`), and a convergent, 100% regioselective 4-step synthesis route validated against USPTO patent precedents.

---

## Table of Contents
1. [Scientific Background](#scientific-background)
2. [Lead Candidate Profile](#lead-candidate-profile)
3. [Phase 0 — Seed Docking, 3D Anchoring & Exit-Vector Audit](#phase-0--seed-docking-3d-anchoring--exit-vector-audit)
4. [Phase 1 — 3D-Guided Fragment Growing & Library Enumeration](#phase-1--3d-guided-fragment-growing--library-enumeration)
5. [Phase 2 — CNS ADMET, MedChem & BBB Oracle Filtering](#phase-2--cns-admet-medchem--bbb-oracle-filtering)
6. [Phase 3 — Ensemble Docking, ADME/Toxicity Audit & hERG Consensus](#phase-3--ensemble-docking-admetoxicity-audit--herg-consensus)
7. [Phase 4 — Automated Retrosynthetic Accessibility Screening (AiZynthFinder)](#phase-4--automated-retrosynthetic-accessibility-screening-aizynthfinder)
8. [Phase 5 — Explicit-Solvent Molecular Dynamics Validation (OpenMM)](#phase-5--explicit-solvent-molecular-dynamics-validation-openmm)
9. [Synthetic Feasibility Audit & Literature-Anchored Route](#synthetic-feasibility-audit--literature-anchored-route)
10. [Limitations, Roadmap & Reproducibility](#limitations-roadmap--reproducibility)

---

## Scientific Background

The **NLRP3 inflammasome** is a cytosolic innate-immune sensor whose aberrant activation drives sterile inflammation across neurodegenerative, cardiovascular, and metabolic diseases. Small-molecule inhibition of the **NACHT domain allosteric pocket** locks NLRP3 in an inactive conformation, preventing oligomerization and downstream IL-1β/IL-18 maturation.

In the co-crystal structure **PDB `7ALV`**, polar engagement of **`ARG578`** represents a conserved pharmacophoric anchor for potent NLRP3 inhibitors. The goal of this project is to design a synthetically tractable, drug-like, CNS-penetrant non-sulfonylurea scaffold that stably locks onto `ARG578` under explicit-solvent physiological conditions (310 K, 0.15 M NaCl).

---

## Lead Candidate Profile

* **Candidate ID:** `C10_A3_met_4_4_difluoropiperidin_1_yl`
* **Chemical Class:** 3,5,6-Trisubstituted 1,2,4-triazine (`(R)`-enantiomer)
* **Canonical Isomeric SMILES:** `Cc1nnc(NC[C@H]2CCCCO2)nc1CN1CCC(F)(F)CC1`
* **InChIKey:** `PIPZRCYJKGROCI-CYBMUJFWSA-N`
* **Target & Anchor:** NLRP3 NACHT allosteric pocket (`7ALV`) — `ARG578` H-bond occupancy **99.5 ± 0.8%** (3 × 50 ns MD)

| Physicochemical Property (RDKit) | Value | Drug-Likeness Benchmark |
| :--- | :---: | :--- |
| Molecular Formula | C₁₆H₂₅F₂N₅O | — |
| Molecular Weight (MW) | **341.41 Da** *(exact: 341.2027 Da)* | ≤ 500 Da (Lipinski) |
| Wildman–Crippen cLogP | **2.39** | ≤ 5.0 (optimal: 1–3) |
| Topological Polar Surface Area (TPSA) | **63.17 Å²** | ≤ 140 Å² (CNS-compatible < 90 Å²) |
| H-Bond Donors / Acceptors (HBD / HBA) | **1 / 6** | ≤ 5 / ≤ 10 (Lipinski) |
| Rotatable Bonds | **5** | ≤ 10 (Veber) |
| Fraction Csp³ (Fsp³) | **0.81** | ≥ 0.42 (high 3D saturation) |
| Ring Count / Stereocenters | **3 / 1 (`R`)** | Single defined stereocenter |
| Quantitative Estimate of Drug-likeness (QED) | **0.887** | High drug-likeness (> 0.67) |
| Lipinski / Veber Violations | **0 / 0** | Full oral drug-likeness compliance |

## Phase 0 — Seed Docking, 3D Anchoring & Exit-Vector Audit

Before initiating fragment growing, the **9 PAINS/Brenk-clean fragment seeds** (`Candidates #1–#8, #10`) from [`nlrp3-cns-generation`](https://github.com/simonhuang1909/nlrp3-cns-generation/) were redocked into the NLRP3 NACHT allosteric site (**PDB: `7ALV`, Chain A**) and audited in 3D against the co-crystallized reference inhibitor **`RM5`** to verify pocket anchoring and identify optimal chemical exit vectors.

### Protocol (`phase0_dock_seeds.py` & `phase0_audit_3d.py`)
* **Receptor Preparation:** Chain A of `7ALV` extracted (primary alternate conformations retained) and converted to PDBQT with OpenBabel (polar hydrogens added at **pH 7.4**).
* **Ligand Preparation & Docking:** 3D conformers generated via RDKit (`ETKDGv3`, `MMFF94` optimization, `seed = 42`), converted to PDBQT via **Meeko**, and docked using **AutoDock Vina** (`exhaustiveness = 8`, `n_poses = 5`, `seed = 42`) inside a **20 × 20 × 20 Å** box centered on the `RM5` centroid.
* **3D Interaction & Exit-Vector Audit:** Top-ranked poses (`MODEL 1`) were evaluated for polar contacts (`N/O/S` heavy-atom distance ≤ 3.5 Å), hydrophobic contacts (`C–C` ≤ 4.0 Å on aliphatic/aromatic residues), and interaction overlap with `RM5`. Unoccupied `RM5` heavy atoms (`> 2.5 Å` from the docked fragment) defined the target subpocket centroid used to select the closest fragment **exit-vector atom** for growing.
* **Selection Criteria:** `GO` = ≥ 2 polar contacts and ≥ 4 interactions shared with `RM5`; `CHECK` = 1 polar contact or lower overlap; `NO-GO` = 0 polar contacts.

### Phase 0 Results (`phase0_interactions.csv`)

| Candidate | Heavy Atoms | Polar Contacts (≤ 3.5 Å) | Shared `RM5` Polar | Hydrophobic (≤ 4.0 Å) | `RM5` Overlap (%) | Exit-Vector Atom | Dist. to Empty Subpocket (Å) | Unoccupied `RM5` Atoms | Polar Residues | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| Candidate #1 | 18 | 1 | 1 | 8 | 66.7% | `N (#11)` | 4.20 | 7 | `ARG578` | CHECK |
| **Candidate #2** | 16 | 2 | 2 | 7 | 55.6% | `N (#5)` | 1.51 | 7 | `ARG351, ARG578` | **GO** |
| **Candidate #3** | 17 | 2 | 1 | 7 | 44.4% | `O (#14)` | 3.16 | 8 | `ARG578, TYR443` | **GO** |
| Candidate #4 | 15 | 1 | 1 | 5 | 44.4% | `O (#13)` | 3.11 | 7 | `ARG578` | CHECK |
| Candidate #5 | 16 | 1 | 1 | 4 | 55.6% | `C (#15)` | 2.81 | 15 | `ARG578` | CHECK |
| **Candidate #6** | 18 | 3 | 1 | 7 | 44.4% | `O (#15)` | 3.56 | 5 | `ARG578, THR439, TYR443` | **GO** |
| **Candidate #7** | 18 | 2 | 2 | 4 | 55.6% | `C (#11)` | 2.78 | 3 | `ALA228, ARG578` | **GO** |
| Candidate #8 | 17 | 1 | 1 | 6 | 66.7% | `C (#15)` | 1.01 | 14 | `ARG578` | CHECK |
| **Candidate #10** | **15** | **2** | **1** | **6** | **55.6%** | **`C (#4)`** | **2.70** | **15** | **`ARG578, TYR632`** | **GO** |

### Key Takeaways
* **Universal `ARG578` Engagement:** All **9/9** clean fragments form a polar contact with the conserved **`ARG578`** anchor (mean `RM5` interaction overlap: **54.3 ± 8.7%**; 0 `NO-GO`).
* **5 `GO` Seeds Advanced:** **Candidates #2, #3, #6, #7, and #10** passed all 3D anchoring thresholds.
* **Why Candidate #10 Stood Out for Growing:** Among the 5 `GO` seeds, **Candidate #10** combined the most compact fragment size (**15 heavy atoms**), dual polar anchoring (`ARG578` + `TYR632`), and the largest unoccupied `RM5` subpocket (**15 unoccupied `RM5` atoms** vs. 3–8 for the other `GO` hits), offering maximum headroom for substituent growth from exit vector **`C (#4)`** (`2.70 Å` from the empty subpocket).

## Phase 1 — 3D-Guided Fragment Growing & Library Enumeration

Starting from the **5 `GO` fragment seeds** identified in Phase 0 (`Candidates #2, #3, #6, #7, #10`), a 3D-guided fragment-growing library was enumerated to expand into the unoccupied region of the `RM5` binding pocket while maintaining CNS-compatible physicochemical properties.

### Growing Protocol (`phase1_fragment_grow.py`)
* **3D Exit-Vector Selection:** For each docked seed (`MODEL 1` from AutoDock Vina, with exact bond orders and aromaticity transferred from canonical SMILES via RDKit `AssignBondOrdersFromTemplate`), the **top 2 chemically substitutable carbon atoms (`C–H`)** pointing closest to the centroid of unoccupied `RM5` heavy atoms (`> 2.5 Å` from the seed) were selected. Restricting substitution to `C–H` positions preserved all polar H-bond anchors; α-nitrile carbons were excluded to avoid reactive motifs.
* **Combinatorial Expansion:** Each exit vector was combined across **3 short linkers** (`direct`, `methylene` `-CH₂-`, and `ether` `-O-`, with unstable `O–N`/`O–O` bonds excluded) and **42 curated CNS-friendly R-groups** spanning four classes:
  * *sp³-rich & fluorinated aliphatics/cyclics* (18 groups, 0 Å² TPSA)
  * *Compact aryls & fluorinated aryls* (11 groups, 0 Å² TPSA, targeting π-stacking with `PHE575`/`TYR632`)
  * *Compact oxygen-containing & sp³ heterocycles* (8 groups, ~9–12 Å² TPSA, including `4,4-difluoropiperidin-1-yl`)
  * *Compact heteroaryls* (5 groups, ~13–18 Å² TPSA)
* **Lead-Like Pre-Filter:** Deduplicated analogues were filtered on `MW 310–430 Da`, `cLogP 0.5–4.5`, and `TPSA ≤ 85 Å²` prior to docking.

### Enumeration Summary (`grown_candidates.csv`)

A total of **752 unique lead-like analogues** were generated (**273** methylene, **249** ether, **230** direct), of which **190 (25.3%)** already satisfied the strict CNS physicochemical box (`MW 320–420 Da`, `cLogP 1.5–3.5`, `TPSA ≤ 80 Å²`, `HBD ≤ 2`). Overall library distributions: `MW = 341.1 ± 21.5 Da`, `cLogP = 3.31 ± 0.63`, `TPSA = 71.9 ± 7.4 Å²`, `Fsp³ = 0.56 ± 0.15`, `QED = 0.85 ± 0.05` (all `HBD = 1`).

| Seed | Exit Vectors (Atom Index, Env., Dist. to Empty Subpocket) | Analogues Retained | Mean MW (Da) | Mean cLogP | Mean TPSA (Å²) | Mean QED |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Candidate #2** | `C#3` (aromatic, 3.29 Å), `C#5` (aromatic, 3.90 Å) | 122 | 334.8 | 3.03 | 75.3 | 0.87 |
| **Candidate #3** | `C#15` (ring sp³, 3.50 Å), `C#10` (aliphatic, 3.88 Å) | 162 | 341.2 | 3.24 | 75.6 | 0.85 |
| **Candidate #6** | `C#16` (ring sp³, 3.57 Å), `C#17` (ring sp³, 3.95 Å) | 191 | 346.9 | 3.37 | 75.8 | 0.82 |
| **Candidate #7** | `C#10` (aliphatic, 2.78 Å), `C#11` (aliphatic, 2.80 Å) | 177 | 344.4 | 3.62 | 65.5 | 0.84 |
| **Candidate #10** | **`C#3` (aromatic, 2.70 Å)**, `C#7` (aliphatic, 3.67 Å) | **100** | **331.7** | **3.05** | **65.3** | **0.88** |
| **Total / Mean** | **10 exit vectors across 5 scaffolds** | **752** | **341.1** | **3.31** | **71.9** | **0.85** |

*Notable observation:* **Candidate #10** (`Cc1cnc(NC[C@H]2CCCCO2)nn1`) produced the highest mean drug-likeness (**QED = 0.88**) and lowest mean TPSA (**65.3 Å²**) of all five series, with its top exit vector **`C#3`** (`aromatic_C`, `2.70 Å` from the empty `RM5` subpocket) directly giving rise to all three eventual Phase 5 finalists (`dir`, `met`, and `eth` analogues).

## Phase 2 — CNS ADMET, MedChem & BBB Oracle Filtering

The **752 lead-like analogues** generated in Phase 1 were subjected to a multi-stage CNS drug-likeness, medicinal chemistry, synthetic accessibility, and deep-learning blood–brain barrier (BBB) permeability funnel to prioritize high-quality CNS candidates before docking.

### Filtering Protocol (`phase2_admet_filter.py`)
1. **Strict CNS Physicochemical Box:** `MW 320–420 Da`, `cLogP 1.5–3.5`, `TPSA ≤ 80 Å²`, and `HBD ≤ 2`.
2. **Medicinal Chemistry & Chemical Stability:** Zero **PAINS** alerts, zero **Brenk** alerts, zero **unstable geminal acetal/hemiaminal** motifs (`[OX2,NX3;!$(NC=O)]-[CX4]-[OX2]`), **Pfizer CNS MPO ≥ 4.0** (6-component desirability score, 0–6 scale, including a basic aliphatic amine pKa proxy), and **QED ≥ 0.60**.
3. **Synthetic Accessibility:** RDKit **SA Score ≤ 3.5**.
4. **BBB Permeability Prediction:** Pre-trained Graph Neural Network (**`BBBOracle`** from `nlrp3-cns-generation`) requiring predicted **`P(BBB+) ≥ 0.75`**.
5. **Composite Ranking Score:** Survivors were ranked by:
   $$\text{Phase 2 Score} = 0.35\,P(\text{BBB+}) + 0.30\,\frac{\text{CNS MPO}}{6} + 0.20\,\text{QED} + 0.15\,\text{SA}_{\text{norm}}$$

### Stepwise Filtering Funnel (`all_scored_phase2.csv` → `filtered_candidates.csv`)

| Stage | Filter Criterion | Surviving Analogues | Retention (%) |
| :---: | :--- | :---: | :---: |
| 0 | Phase 1 input library | 752 | 100.0% |
| 1 | Strict CNS physicochemical box (`MW`/`cLogP`/`TPSA`/`HBD`) | 190 | 25.3% |
| 2 | + MedChem & stability (`PAINS`/`Brenk`/`acetal`/`CNS MPO ≥ 4.0`/`QED ≥ 0.60`) | 176 | 23.4% |
| 3 | + Synthetic Accessibility (`SA Score ≤ 3.5`) | 94 | 12.5% |
| 4 | + `BBBOracle` (`P(BBB+) ≥ 0.75`) | **91** | **12.1%** |

Across the full 752-compound input library, **0** triggered PAINS alerts, while **80** triggered Brenk alerts, **115** contained unstable geminal acetal/hemiaminal motifs (from ether-linked heterocycles), and **431** exceeded `SA Score > 3.5` (making synthetic accessibility the main secondary bottleneck after the CNS box).

### Survivors Breakdown by Seed (`n = 91`)

Overall survivor profile: `MW = 333.0 ± 9.5 Da`, `cLogP = 3.07 ± 0.39`, `TPSA = 68.3 ± 4.6 Å²`, `CNS MPO = 5.17 ± 0.22`, `QED = 0.883 ± 0.023`, `SA Score = 3.18 ± 0.20`, and `P(BBB+) = 0.945 ± 0.054`.

| Seed | Input Analogues | Phase 2 Survivors | Pass Rate (%) | Mean CNS MPO | Mean QED | Mean SA Score | Mean `P(BBB+)` | Mean Phase 2 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Candidate #10** | **100** | **41** | **41.0%** | **5.24** | **0.885** | **3.05** | **0.958** | **0.863** |
| Candidate #2 | 122 | 30 | 24.6% | 5.19 | 0.882 | 3.20 | 0.950 | 0.852 |
| Candidate #3 | 162 | 12 | 7.4% | 5.03 | 0.888 | 3.40 | 0.903 | 0.823 |
| Candidate #6 | 191 | 5 | 2.6% | 4.93 | 0.868 | 3.41 | 0.936 | 0.825 |
| Candidate #7 | 177 | 3 | 1.7% | 4.86 | 0.872 | 3.44 | 0.896 | 0.808 |
| **Total / Mean** | **752** | **91** | **12.1%** | **5.17** | **0.883** | **3.18** | **0.945** | **0.850** |

### Key Takeaways & Tracking of Eventual Phase 5 Finalists
* **Dominance of the Candidate #10 Series:** **Candidate #10** achieved by far the highest survival rate (**41.0%**, accounting for 45% of all 91 survivors), alongside the best mean CNS MPO (**5.24**), lowest SA Score (**3.05**), and highest predicted BBB permeability (**`P(BBB+) = 0.958`**).
* **Phase 2 Standing of the Three Eventual MD Finalists:**
  * `C10_A3_dir_4_4_difluoropiperidin_1_yl` — **Rank #1 / 91** (`CNS MPO = 5.635`, `QED = 0.916`, `SA = 3.310`, `P(BBB+) = 0.9941`, `Score = 0.8936`)
  * `C10_A3_eth_4_4_difluorocyclohexyl` — **Rank #30 / 91** (`CNS MPO = 5.216`, `QED = 0.887`, `SA = 3.372`, `P(BBB+) = 0.9941`, `Score = 0.8650`)
  * **`C10_A3_met_4_4_difluoropiperidin_1_yl`** — **Rank #33 / 91** (`CNS MPO = 5.137`, `QED = 0.887`, `SA = 3.280`, `P(BBB+) = 0.9928`, `Score = 0.8633`)

## Phase 3 — Ensemble Docking, ADME/Toxicity Audit & hERG Consensus

The **91 CNS-compliant survivors** from Phase 2 were evaluated through a three-step structural and safety funnel: dual-conformation ensemble docking (`phase3_docking_3d.py`), multi-endpoint ADME/toxicity profiling (`phase3b_safety_audit.py`), and large-scale hERG consensus validation (`phase3c_herg_consensus.py`).

### 3A. Dual-Conformation Ensemble Docking (`7ALV` & `8RI2`)
* **Receptor Preparation:** Two distinct NLRP3 NACHT allosteric conformations — **PDB `7ALV`** (co-crystallized with `RM5`) and **PDB `8RI2`** (co-crystallized with `A1H02`) — were processed with `gemmi` (Chain A polymer only, alternate conformations and non-protein atoms removed) and protonated at **pH 7.4** with OpenBabel.
* **Docking Protocol (`phase3_docking_3d.py`):** 3D conformers generated with RDKit (`ETKDGv3` + `MMFF94`, `seed = 42`), converted via Meeko, and docked with **AutoDock Vina** (`exhaustiveness = 12`, `n_poses = 5`, `seed = 42`, `20 × 20 × 20 Å` box centered on each co-crystallized ligand). The **5 parent `GO` seeds** were benchmarked under identical conditions to quantify affinity gains ($\Delta\Delta G = \text{Vina}\_{\text{grown}} - \text{Vina}\_{\text{seed}}$).
* **Ensemble Results (`n = 91`):**
  * **Strong Affinity Gain:** Fragment growing improved mean ensemble affinity to **`-8.34 ± 0.30 kcal/mol`** (`7ALV`: `-8.45 ± 0.31`; `8RI2`: `-8.22 ± 0.38`), representing a mean gain of **`-1.97 ± 0.39 kcal/mol`** over parent seeds (**78/91** gained ≥ 1.5 kcal/mol; mean Ligand Efficiency `LE = 0.348 ± 0.011 kcal/mol/HA`). For reference, parent **Candidate #10** scored `-6.35` (`7ALV`) and `-5.91` (`8RI2`) (`mean = -6.13 kcal/mol`).
  * **Pharmacophore Conservation:** **`76/91`** analogues preserved a polar contact (≤ 3.5 Å) with **`ARG578`** in **both** `7ALV` and `8RI2` (`79/91` in `7ALV`, `77/91` in `8RI2`), and **`66/91`** met both 3D criteria (`Vina_mean ≤ -8.0 kcal/mol` and dual `ARG578` anchoring).

### 3B–3C. ADME/Toxicity Audit & hERG Consensus Refinement
All 91 docked leads were scored with pre-trained TDC Random Forest oracles (`Morgan FP r=2, 2048 bits` + 8 RDKit physicochemical descriptors) across six endpoints: **Aqueous Solubility (`AqSolDB`, `LogS ≥ -5.0`)**, **CYP3A4 inhibition (`< 0.50`)**, **P-gp efflux (`< 0.50`)**, **DILI (`< 0.50`)**, **AMES mutagenicity (`< 0.50`)**, and **hERG cardiotoxicity (`< 0.50`)**.

* **Resolving Small-Sample hERG Bias:** Among the 66 3D-passing leads, **0/66** failed P-gp efflux and **0/66** failed aqueous solubility (`17/66` failed CYP3A4, `11/66` AMES, `46/66` DILI). However, the original TDC `hERG` oracle (trained on only **655 compounds**) flagged **63/66** leads, leaving only **1** strict survivor. To mitigate small-dataset false positives, a second independent Random Forest model was trained on the **13.4k-compound TDC `hERG_Karim`** dataset (scaffold split), which flagged only **34/66** leads. Requiring both `hERG_Karim < 0.50` and `hERG_consensus = 0.5 × (hERG + hERG_Karim) < 0.50` alongside all 3D, ADME, DILI, and AMES gates yielded a clean **5-compound final consensus shortlist** (`final_shortlist_consensus.csv`).

| Stage | Filter Criterion | Surviving Leads |
| :---: | :--- | :---: |
| 0 | Phase 2 CNS survivors (ensemble-docked) | 91 |
| 1 | Pass 3D (`Vina_mean ≤ -8.0 kcal/mol` & `ARG578` in `7ALV` + `8RI2`) | 66 |
| 2 | + Pass ADME (`CYP3A4 < 0.50`, `P-gp < 0.50`, `LogS ≥ -5.0`) | 49 |
| 3a | + Strict Safety (original 655-cmpd `hERG`, `DILI`, `AMES < 0.50`) | 1 |
| **3b** | **+ Consensus Safety (`hERG_Karim`, `hERG_consensus`, `DILI`, `AMES < 0.50`)** | **5** |

### Final Phase 3 Consensus Shortlist (`final_shortlist_consensus.csv`)

All **5/5** surviving leads belong to the **Candidate #10** (`1,2,4-triazine`) scaffold, combining strong ensemble binding (`-8.20` to `-8.68 kcal/mol`, `ΔΔG = -2.07` to `-2.55 kcal/mol`), very high predicted BBB permeability (`P(BBB+) ≥ 0.988`), and clean ADME/toxicity margins:

| Rank | Candidate ID | `7ALV` (kcal/mol) | `8RI2` (kcal/mol) | Mean Vina (ΔΔG) | LE | `P(BBB+)` | `hERG` (Karim / Cons.) | `DILI` | `AMES` | `CYP3A4` | `P-gp` | `LogS` | Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `C10_A3_dir_4_4_difluorocyclohexyl` | -8.75 | -8.50 | -8.63 (-2.50) | 0.375 | 0.988 | 0.437 / 0.462 | 0.367 | 0.320 | 0.237 | 0.197 | -4.16 | 0.7645 |
| 2 | `C10_A3_eth_4_4_difluorocyclohexyl` | -8.76 | -8.61 | -8.68 (-2.55) | 0.362 | 0.994 | 0.377 / 0.445 | 0.393 | 0.430 | 0.267 | 0.203 | -3.89 | 0.7638 |
| 3 | `C10_A3_dir_4_4_difluoropiperidin_1_yl` | -8.24 | -8.42 | -8.33 (-2.20) | 0.362 | 0.994 | 0.397 / 0.466 | 0.410 | 0.357 | 0.190 | 0.190 | -3.31 | 0.7344 |
| **4** | **`C10_A3_met_4_4_difluoropiperidin_1_yl`** | **-8.84** | **-7.87** | **-8.36 (-2.23)** | **0.348** | **0.993** | **0.417 / 0.499** | **0.377** | **0.360** | **0.217** | **0.233** | **-3.03** | **0.7287** |
| 5 | `C10_A7_eth_4_4_difluorocyclohexyl` | -8.32 | -8.08 | -8.20 (-2.07) | 0.342 | 0.988 | 0.404 / 0.490 | 0.433 | 0.377 | 0.323 | 0.223 | -3.88 | 0.7007 |

*Notable observation:* **`C10_A3_met_4_4_difluoropiperidin_1_yl`** achieved both the **strongest `7ALV` docking affinity (`-8.84 kcal/mol`)** and the **best predicted aqueous solubility (`LogS = -3.03`)** among all 5 shortlisted leads.

## Phase 4 — Automated Retrosynthetic Accessibility Screening (AiZynthFinder)

To ensure that only synthetically tractable leads entered costly explicit-solvent MD simulations, the **5 consensus shortlisted candidates** from Phase 3c (`final_shortlist_consensus.csv`) were evaluated via automated tree-search retrosynthesis.

### Protocol (`phase4_retrosynthesis.py`)
* **Engine & Models:** **AiZynthFinder** configured with the public **USPTO** neural expansion policy, reaction filter policy, and **ZINC** commercial building-block stock.
* **Advancement Criterion:** Only candidates **fully solved** to in-stock ZINC precursors (`retro_solved = True`, 0 missing precursors) advanced to Phase 5 MD. For every compound, the top-ranked route (`.json` and `.png`) was archived in `data/phase4_retrosynthesis/routes/`.

### Retrosynthesis Results (`retrosynthesis_summary.csv`)

| Phase 3c Rank | Candidate ID | Mean Vina (kcal/mol) | SA Score | Solved | Best Route Steps | Solved / Total Routes | Top Score | In-Stock / Missing Precursors | Verdict |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `C10_A3_dir_4_4_difluorocyclohexyl` | -8.63 | 3.42 | No | 6 | 0 / 143 | 0.798 | 5 / 1 (`Cc1nnc(Cl)[nH]c1=O`) | Discarded |
| **2** | **`C10_A3_eth_4_4_difluorocyclohexyl`** | **-8.68** | **3.37** | **Yes** | **2** | **7 / 105** | **0.994** | **3 / 0** | **Advanced to Phase 5** |
| **3** | **`C10_A3_dir_4_4_difluoropiperidin_1_yl`** | **-8.33** | **3.31** | **Yes** | **3** | **6 / 113** | **0.987** | **4 / 0** | **Advanced to Phase 5** |
| **4** | **`C10_A3_met_4_4_difluoropiperidin_1_yl`** | **-8.36** | **3.28** | **Yes** | **5** | **6 / 139** | **0.963** | **5 / 0** | **Advanced to Phase 5** |
| 5 | `C10_A7_eth_4_4_difluorocyclohexyl` | -8.20 | 3.41 | No | 5 | 0 / 113 | 0.805 | 5 / 1 (`Cc1cnc(O)nn1`) | Discarded |

### Key Takeaways
* **3/5 Leads Solved:** Retrosynthetic triage cleanly filtered out the two unresolved scaffolds — including the top Phase 3c scorer (`C10_A3_dir_4_4_difluorocyclohexyl`), which dead-ended on an unavailable chlorinated triazinone core (`Cc1nnc(Cl)[nH]c1=O`) — advancing **3 fully resolved `C10_A3` analogues** (`eth`, `dir`, and `met`) to explicit-solvent MD.
* **Route-Length Trade-Off:** Although `C10_A3_met_4_4_difluoropiperidin_1_yl` required more steps in AiZynthFinder's raw tree (5 steps vs. 2–3 for `eth`/`dir`), it had the lowest RDKit SA Score (`3.28`) among the five finalists and was retained for MD testing, after which its raw 5-step tree underwent a dedicated bench-level chemical audit and redesign (see [Synthetic Feasibility Audit](#synthetic-feasibility-audit--literature-anchored-route)).

## Phase 5 — Explicit-Solvent Molecular Dynamics Validation (OpenMM)

To distinguish true dynamic binders from static docking artifacts, the **3 retrosynthetically solved `C10_A3` finalists** from Phase 4 were simulated in explicit solvent bound to the NLRP3 NACHT domain (**PDB: `7ALV`**).

### Simulation Protocol (`notebooks/phase5_openmm_md.ipynb`)
* **Engine & Environment:** OpenMM (CUDA, mixed precision), solvated in a TIP3P water box with **0.15 M NaCl** (~78,000–80,500 atoms).
* **Integrator & Ensemble:** `LangevinMiddleIntegrator` at **310 K**, 1.0 ps⁻¹ friction coefficient, **4 fs** timestep enabled by Hydrogen Mass Repartitioning (HMR, 4.0 amu) and `HBonds` constraints; NPT ensemble (`MonteCarloBarostat`).
* **Equilibration:** 2,000 steps of energy minimization, followed by 100 ps restrained equilibration (*k* = 1000 kJ·mol⁻¹·nm⁻²) and 100 ps gentle restraint release (*k* = 100 kJ·mol⁻¹·nm⁻²) prior to unrestrained production.

### 1. Initial 20 ns Triage of the 3 Finalists

Explicit-solvent MD cleanly separated the three close `C10_A3` analogues, eliminating both the **ether-linked** (`eth`) and **direct-linked** (`dir`) derivatives while retaining the **methylene-linked** (`met`) 4,4-difluoropiperidine as the sole stable binder:

| Candidate ID | Linker / Tail | Sim. Time | Protein Cα RMSD (Å) | Ligand RMSD Mean (Å) | Ligand RMSD Last 25% (Å) | `ARG578` Min Dist (Å) | `ARG578` Occ. ≤ 3.5 Å | `ARG578` Occ. ≤ 4.0 Å | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`C10_A3_met_4_4_difluoropiperidin_1_yl`** | **`-CH₂-` / 4,4-diF-pip** | **20 ns** | **1.93 ± 0.24** | **2.12 ± 0.83** | **1.62** | **2.95** | **99.9%** | **100.0%** | **Lead #1 (Selected)** |
| `C10_A3_eth_4_4_difluorocyclohexyl` | `-O-` / 4,4-diF-cHex | 20 ns | 2.29 ± 0.40 | 2.98 ± 1.24 | 4.61 | 3.84 | 56.9% | 61.0% | Discarded (detaches ~6 ns, flips) |
| `C10_A3_dir_4_4_difluoropiperidin_1_yl` | Direct / 4,4-diF-pip | 20 ns | 1.68 ± 0.25 | 3.12 ± 0.75 | 4.24 | 4.30 | 8.0% | 23.7% | Discarded (loses `ARG578` immediately) |

### 2. Independent Triplicate Validation (3 × 50 ns = 150 ns Cumulative)

To verify reproducibility and rule out slow conformational drift, **`C10_A3_met_4_4_difluoropiperidin_1_yl`** was simulated across **three independent 50 ns replicates** initialized with distinct random seeds (`seed = 42, 101, 202`) for atomic velocities, thermostat, and barostat.

| Replicate | Sim. Time | Protein Cα RMSD (Å) | Ligand RMSD Mean (Å) | Ligand RMSD Last 25% (Å) | `ARG578` Min Dist (Å) | `ARG578` Occ. ≤ 3.5 Å | `ARG578` Occ. ≤ 4.0 Å |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rep 1 (`seed = 42`) | 50 ns | 2.14 | 2.02 ± 0.59 | 2.19 | 2.97 | 98.6% | 99.4% |
| Rep 2 (`seed = 101`) | 50 ns | 2.35 | 2.24 ± 0.40 | 2.21 | 2.93 | 100.0% | 100.0% |
| Rep 3 (`seed = 202`) | 50 ns | 2.19 | 1.77 ± 0.41 | 2.11 | 2.95 | 99.8% | 100.0% |
| **Mean ± SD (*n* = 3)** | **150 ns** | **2.23 ± 0.11** | **2.01 ± 0.23** | **2.17 ± 0.05** | **2.95 ± 0.02** | **99.5 ± 0.8%** | **99.8 ± 0.3%** |

![Triplicate 50 ns MD Validation](results/phase5_md/C10_A3_met_4_4_difluoropiperidin_1_yl/md_analysis_triplicate_50ns.png)

### Key Dynamic Findings
* **Tight Inter-Replicate Convergence:** All three independent runs settle into the same equilibrium binding pose over the final 12.5 ns (`2.17 ± 0.05 Å` inter-replicate SD).
* **Locked `ARG578` Pharmacophore Anchor:** The polar interaction with **`ARG578`** remains engaged **99.5 ± 0.8%** of the time below the 3.5 Å H-bond cutoff (`2.95 ± 0.02 Å` mean distance), resisting explicit water competition across 150 ns.
* **Structure–Dynamics Relationship:** The single **methylene spacer (`-CH₂-`)** supplies the exact conformational freedom needed to anchor the 1,2,4-triazine core on `ARG578` while seating the 4,4-difluoropiperidine ring in the hydrophobic subpocket; removing the spacer (`dir`) prevents optimal anchoring, while replacing it with an ether-linked difluorocyclohexyl (`eth`) leads to early detachment and pose flipping despite its slightly higher static docking score.

---

## Synthetic Feasibility Audit & Literature-Anchored Route

### Bench-Level Audit of Raw AiZynthFinder Output
Although AiZynthFinder resolved **`C10_A3_met_4_4_difluoropiperidin_1_yl`** to commercial ZINC stock in 5 steps (`rank04_C10_A3_met_4_4_difluoropiperidin_1_yl_route.json`), a chemical and forward-prediction (`sagawa/ReactionT5v2-forward`) audit exposed three practical flaws in the automated tree:
1. **Inverted Regioselectivity (Step 1):** Radical bromination (NBS) of `3-chloro-5,6-dimethyl-1,2,4-triazine` predominantly targets the undesired **C6-methyl** over C5 (`ReactionT5v2` Rank 0 = C6-Br regioisomer; desired C5-Br only Rank 1).
2. **Protecting-Group Chemoselectivity Risks (Steps 2 & 4):** Benzyl ether protection/deprotection risks competitive SₙAr at C3-Cl, reduction of the 1,2,4-triazine ring under H₂/Pd/C, or cleavage of the tetrahydropyran ring with BBr₃.
3. **Unrealistic Final Disconnection (Step 5):** Direct coupling of a primary alcohol with 4,4-difluoropiperidine was assigned a `0.34%` policy probability (rank 34) by AiZynthFinder.

### Redesigned Convergent Route (100% Regioselective)
To eliminate regioselectivity ambiguity and protecting groups, a convergent route was designed starting from a **C5=O / C6-Me regio-locked 1,2,4-triazin-5-one** — requiring **4 linear steps** from commercial `6-methyl-3-(methylthio)-1,2,4-triazin-5(2H)-one` (or 6 steps from commodity pyruvic acid + thiosemicarbazide).

![Convergent Synthesis Route](figures/synthesis_route_C10_A3_met.jpg)

Every transformation was validated **7/7** via forward reaction prediction (`sagawa/ReactionT5v2-forward`), and key operating conditions were anchored on patented experimental procedures extracted from the **Open Reaction Database (ORD)**:

| Step | Transformation | Operating Conditions | Validation & ORD Patent Precedent |
| :---: | :--- | :--- | :--- |
| **1a–1b** *(opt.)* | Regioselective cyclization + *S*-methylation | Pyruvic acid (CAS `127-17-3`) + thiosemicarbazide (CAS `79-19-6`), NaOH aq., EtOH/H₂O, 80–100 °C; then MeI, 20 °C | `ReactionT5v2`: Rank 1 (ring-closed) & Rank 0 (tautomer) |
| **B1** *(Branch B)* | Molander BF₃K salt synthesis | BrCH₂BF₃K + 4,4-difluoropiperidine·HCl (CAS `144230-52-4`), K₂CO₃, THF, 70–80 °C, 12 h | `ReactionT5v2`: Rank 0 (air-stable solid) |
| **2** | C5-Chlorination | POCl₃ (5 eq.), DIPEA (1.5 eq.), toluene, 80–100 °C, 2–3 h | `ReactionT5v2`: Rank 0 |
| **3** | Suzuki–Miyaura coupling (Molander) | Pd(OAc)₂ (5 mol%), RuPhos (10 mol%), Cs₂CO₃ (3 eq.), 1,4-dioxane/H₂O (4:1), Ar, 95–100 °C, 12–16 h | `ReactionT5v2`: Rank 0 (selective C5-Cl vs 3-SMe); ORD `US09133191B2` (chloro-1,2,4-triazine Suzuki, 47–65% isolated) |
| **4** | Selective sulfide oxidation | Na₂WO₄·2H₂O (5–10 mol%), 50% H₂O₂, HOAc (protonates piperidine N to prevent *N*-oxidation), MeOH, 55–65 °C, 4–5 h; quench 10% Na₂S₂O₃ | `ReactionT5v2`: Rank 0; ORD `US08471005B2` (1,2,4-triazine `-SMe` → `-SO2Me`, **67–97%**) |
| **5** | Mild SₙAr (chiral retention) | `(R)-(THP-2-yl)methanamine` (CAS `885331-26-0`), DIPEA (2 eq.), 1,4-dioxane or THF, 25–60 °C, overnight (or DCM, rt) | `ReactionT5v2`: Rank 0; ORD `US08697685B2`, `US06150373`, `US07772246B2` (**88–100%**) |

* **Discovery-Scale Reagent Estimate:** **~400–900 €** in catalog building blocks to prepare a 50–100 mg batch (sufficient for ¹H/¹⁹F NMR, LC-MS, and initial *in vitro* IC₅₀ testing). Screening the racemic `(THP-2-yl)methanamine` (CAS `6628-83-7`) first provides a lower-cost entry point prior to enantiopure `(R)` synthesis.

---

## Limitations, Roadmap & Reproducibility

### Limitations & *In Vitro* Next Steps
* **Kinetic Stability vs. Absolute Affinity:** Unbiased explicit-solvent MD confirms conformational stability once bound, but does not measure absolute binding free energy (ΔG) or desolvation penalties. **FEP** or **MM-GBSA/PBSA** rescoring is the logical next computational step.
* **Strengthening `ARG578` Engagement & Metabolic Stability:** Unlike classical sulfonylurea NLRP3 inhibitors that form an electrostatic salt bridge with `ARG578`, `C10_A3_met_4_4_difluoropiperidin_1_yl` relies on a neutral polar interaction. If initial *in vitro* potency proves modest, the low baseline TPSA (`63.17 Å²`) leaves physicochemical headroom to explore weakly acidic bioisosteres or ester prodrug strategies to boost affinity without sacrificing BBB permeability, alongside microsomal stability profiling of the benzylic-like `-CH₂-` linker.
* **Focused Analogue Series:** Rather than advancing a single isolated molecule, medicinal chemistry best practice is to synthesize **`C10_A3_met_4_4_difluoropiperidin_1_yl`** alongside **5–10 close analogues** preserving the `1,2,4-triazine` core and `-CH₂-` linker (varying the fluorinated piperidine or THP ring) to establish early SAR.
* **Primary Experimental Assays:** Measure NLRP3-dependent **IL-1β release inhibition (IC₅₀)** in LPS/nigericin-stimulated THP-1 macrophages alongside cytotoxicity (CellTiter-Glo), kinetic aqueous solubility, and patch-clamp hERG verification.

### Repository Structure
Large binary MD trajectories (`*.dcd`, `*.chk`, `system.xml`), downloadable public datasets (`data/aizynth_data/`, `data/structures/`, `data/tdc/`), and bulky protein–ligand PDB complexes are excluded via `.gitignore`; all source code, lightweight metrics, and publication figures are tracked here.

```text
├── README.md
├── requirements.txt
├── LICENCE
├── src/
│   ├── bbb_oracle.py                       # Pre-trained GNN BBB permeability oracle wrapper
│   ├── phase0_dock_seeds.py                # AutoDock Vina seed redocking (7ALV)
│   ├── phase0_audit_3d.py                  # 3D anchoring & RM5 exit-vector audit
│   ├── phase1_fragment_grow.py             # 3D-guided fragment growing (752 analogues)
│   ├── phase2_admet_filter.py              # CNS MPO, MedChem, SA & BBBOracle funnel (91 survivors)
│   ├── phase3_docking_3d.py                # Dual-conformation ensemble docking (7ALV + 8RI2)
│   ├── phase3b_safety_audit.py             # TDC ADME & toxicity oracle audit
│   ├── phase3c_herg_consensus.py           # 13.4k hERG_Karim consensus refinement (5 leads)
│   └── phase4_retrosynthesis.py            # AiZynthFinder USPTO + ZINC screening (3 leads)
├── notebooks/
│   └── phase5_openmm_md.ipynb              # OpenMM explicit-solvent MD (20 ns + 3 × 50 ns)
├── checkpoints/
│   ├── admet_oracles.joblib
│   ├── bbb_gnn.pt
│   └── bbb_scaler.joblib
├── figures/
│   └── synthesis_route_C10_A3_met.jpg      # Redesigned convergent synthesis tree
├── data/
│   ├── seeds/top10_candidates.csv          # Parent seed fragments & redocking scores
│   ├── phase0_audit/phase0_interactions.csv
│   ├── phase1_grown/grown_candidates.csv
│   ├── phase2_filtered/                    # all_scored_phase2.csv & filtered_candidates.csv
│   ├── phase3_docking/                     # Ensemble docking, safety & consensus shortlist CSVs
│   └── phase4_retrosynthesis/              # retrosynthesis_summary.csv & raw AiZynthFinder routes/
└── results/
    └── phase5_md/
        ├── phase5_md_summary.csv           # 20 ns triage comparison (Top 3 leads)
        ├── C10_A3_dir_4_4_difluoropiperidin_1_yl/
        ├── C10_A3_eth_4_4_difluorocyclohexyl/
        └── C10_A3_met_4_4_difluoropiperidin_1_yl/
            ├── 20ns/
            ├── rep1/                       # 50 ns, seed=42
            ├── rep2/                       # 50 ns, seed=101
            ├── rep3/                       # 50 ns, seed=202
            ├── triplicate_50ns_summary.csv
            └── md_analysis_triplicate_50ns.png
```

### Reproducing the Pipeline (Phases 0–5)

#### 1. Environment Setup
Python **3.10–3.12** and **OpenBabel** (`obabel` CLI, required for pH 7.4 receptor protonation in Phases 0 and 3) are required:

```bash
# Clone the repository
git clone https://github.com/simonhuang1909/nlrp3-cns-hit-to-lead.git
cd nlrp3-cns-hit-to-lead

# Create a Conda env and install dependencies
conda create -n nlrp3 python=3.12 openbabel vina -c conda-forge -y
conda activate nlrp3
pip install -r requirements.txt
```

#### 2. Prerequisites & External Data
* **From [`nlrp3-cns-generation`](https://github.com/simonhuang1909/nlrp3-cns-generation/):** Ensure `data/seeds/top10_candidates.csv` and the pre-trained checkpoints (`checkpoints/bbb_gnn.pt`, `checkpoints/bbb_scaler.joblib`, `checkpoints/admet_oracles.joblib`) are in place (Already bundled in  this repository).
* **RCSB PDB & TDC Datasets:** `7ALV.pdb`, `8RI2.cif`, and the TDC `hERG_Karim` dataset are downloaded automatically by the scripts when missing.
* **AiZynthFinder Public Models (Phase 4):** Download the USPTO policies and ZINC stock into `data/aizynth_data/`:
  ```bash
  download_public_data data/aizynth_data
  ```

#### 3. Run Phases 0 to 4 Sequentially (Local CPU)
Run all commands from the repository root:

```bash
# Phase 0 — Redock the 9 clean seeds into 7ALV & audit 3D anchoring / exit vectors
python src/phase0_dock_seeds.py
python src/phase0_audit_3d.py

# Phase 1 — 3D-guided fragment growing from the 5 GO seeds (752 analogues)
python src/phase1_fragment_grow.py

# Phase 2 — CNS physicochemical box, MedChem, SA Score & BBBOracle funnel (91 survivors)
python src/phase2_admet_filter.py

# Phase 3 — Dual-conformation ensemble docking (7ALV + 8RI2), ADME/Tox audit & hERG consensus (5 leads)
python src/phase3_docking_3d.py
python src/phase3b_safety_audit.py
python src/phase3c_herg_consensus.py

# Phase 4 — Automated USPTO + ZINC retrosynthesis screening (3 solved leads)
python src/phase4_retrosynthesis.py
```

#### 4. Run Phase 5 Explicit-Solvent MD (GPU / Google Colab)
Open `notebooks/phase5_openmm_md.ipynb` in Google Colab (T4/A100 GPU runtime) to reproduce the 20 ns triage of the 3 finalists and the independent 3 × 50 ns triplicate validation (`seed = 42, 101, 202`) of `C10_A3_met_4_4_difluoropiperidin_1_yl`.

### Tools & References
* **Predecessor Project:** [`nlrp3-cns-generation`](https://github.com/simonhuang1909/nlrp3-cns-generation/) (seed fragments & `BBBOracle` / ADMET checkpoints)
* **Crystal Structures:** NLRP3 NACHT domain — RCSB PDB [`7ALV`](https://www.rcsb.org/structure/7ALV) (`RM5`) & [`8RI2`](https://www.rcsb.org/structure/8RI2) (`A1H02`)
* **Cheminformatics & Docking:** [RDKit](https://www.rdkit.org/), [AutoDock Vina](https://autodock-vina.readthedocs.io/), [Meeko](https://github.com/forlilab/Meeko), [OpenBabel](https://openbabel.org/), [Gemmi](https://gemmi.readthedocs.io/)
* **ADMET & Toxicity Datasets:** [Therapeutics Data Commons (TDC)](https://tdcommons.ai/) (`AqSolDB`, `CYP3A4_Veith`, `Pgp_Broccatelli`, `hERG`, `hERG_Karim`, `DILI`, `AMES`)
* **Retrosynthesis & Forward Validation:** [AiZynthFinder](https://github.com/MolecularAI/aizynthfinder), [ReactionT5v2](https://huggingface.co/spaces/sagawa/ReactionT5) (`sagawa/ReactionT5v2-forward`), [Open Reaction Database (ORD)](https://open-reaction-database.org/) (USPTO patents `US09133191B2`, `US08471005B2`, `US08697685B2`, `US06150373`, `US07772246B2`)
* **Molecular Dynamics:** [OpenMM](https://openmm.org/)
