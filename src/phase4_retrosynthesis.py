import json
import os
import time
import pandas as pd
from aizynthfinder.aizynthfinder import AiZynthFinder

IN_CSV = "data/phase3_docking/final_shortlist_consensus.csv"
CONFIG_YML = "data/aizynth_data/config.yml"
OUT_DIR = "data/phase4_retrosynthesis"
ROUTES_DIR = os.path.join(OUT_DIR, "routes")
OUT_CSV = os.path.join(OUT_DIR, "retrosynthesis_summary.csv")

def select_policies_and_stock(finder: AiZynthFinder) -> None:
    """Select the first available stock, expansion policy, and optional filter policy."""
    if not finder.stock.items:
        raise RuntimeError(f"No stock configured in {CONFIG_YML}.")
    if not finder.expansion_policy.items:
        raise RuntimeError(f"No expansion policy configured in {CONFIG_YML}.")

    finder.stock.select_first()
    finder.expansion_policy.select_first()
    if finder.filter_policy.items:
        finder.filter_policy.select_first()

    print(f"  Stock selected            : {finder.stock.selection}")
    print(f"  Expansion policy selected : {finder.expansion_policy.selection}")
    print(f"  Filter policy selected    : {finder.filter_policy.selection}")

def extract_route_precursors(route_dict: dict) -> tuple[list[str], list[str]]:
    """Recursively collect in-stock and missing leaf precursors from a route dict."""
    in_stock, missing = [], []

    def _walk(node: dict) -> None:
        children = node.get("children", [])
        if node.get("type") == "mol" and not children:
            smi = node.get("smiles", "")
            if node.get("in_stock", False):
                in_stock.append(smi)
            else:
                missing.append(smi)
        for child in children:
            _walk(child)

    _walk(route_dict)
    return sorted(set(in_stock)), sorted(set(missing))

def main() -> None:
    if not os.path.exists(IN_CSV):
        raise FileNotFoundError(f"Missing Phase 3c shortlist: {IN_CSV}")
    if not os.path.exists(CONFIG_YML):
        raise FileNotFoundError(
            f"Missing AiZynthFinder config: {CONFIG_YML}. "
            "Run 'download_public_data data/aizynth_data' first."
        )

    os.makedirs(ROUTES_DIR, exist_ok=True)
    df = pd.read_csv(IN_CSV)
    print(f"=== PHASE 4: AUTOMATED RETROSYNTHESIS ({len(df)} consensus leads) ===")

    finder = AiZynthFinder(configfile=CONFIG_YML)
    select_policies_and_stock(finder)

    rows = []
    t_global = time.time()

    for idx, row in df.iterrows():
        gid = str(row["grown_id"])
        smi = str(row["smiles"])
        t0 = time.time()

        finder.target_smiles = smi
        finder.tree_search()
        finder.build_routes()
        stats = finder.extract_statistics()

        is_solved = bool(stats.get("is_solved", False))
        n_steps = int(stats.get("number_of_steps", -1))
        n_routes = int(stats.get("number_of_routes", 0))
        n_solved_routes = int(stats.get("number_of_solved_routes", 0))
        top_score = float(stats.get("top_score", 0.0))
        search_time = round(time.time() - t0, 1)

        in_stock_smis, missing_smis = [], []
        img_path = ""
        if len(finder.routes) > 0:
            best_dict = finder.routes.dicts[0]
            in_stock_smis, missing_smis = extract_route_precursors(best_dict)

            # Save best route JSON
            json_path = os.path.join(ROUTES_DIR, f"rank{idx + 1:02d}_{gid}_route.json")
            with open(json_path, "w") as f:
                json.dump(best_dict, f, indent=2)

            # Save best route PNG diagram
            img_path = os.path.join(ROUTES_DIR, f"rank{idx + 1:02d}_{gid}_route.png")
            try:
                finder.routes.reaction_trees[0].to_image().save(img_path)
            except Exception as exc:
                print(f"    [WARN] Could not render PNG for {gid}: {exc}")
                img_path = ""

        status_str = "SOLVED" if is_solved else "UNSOLVED"
        print(
            f"  [{idx + 1}/{len(df)}] {gid:38s} | {status_str:8s} | "
            f"steps={n_steps:2d} | solved_routes={n_solved_routes:2d}/{n_routes:2d} | "
            f"top_score={top_score:.3f} | {search_time:5.1f}s"
        )

        out_row = row.to_dict()
        out_row.update({
            "retro_solved": is_solved,
            "retro_n_steps": n_steps,
            "retro_n_routes": n_routes,
            "retro_n_solved_routes": n_solved_routes,
            "retro_top_score": round(top_score, 4),
            "retro_in_stock_precursors": "; ".join(in_stock_smis),
            "retro_missing_precursors": "; ".join(missing_smis),
            "retro_n_precursors_in_stock": len(in_stock_smis),
            "retro_n_precursors_missing": len(missing_smis),
            "retro_route_png": img_path,
            "retro_search_time_s": search_time,
        })
        rows.append(out_row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)

    n_solved_total = int(out_df["retro_solved"].sum())
    print(f"\n=== PHASE 4 COMPLETE ({time.time() - t_global:.1f}s) ===")
    print(f"Solved leads (full route from commercial ZINC stock): {n_solved_total}/{len(out_df)}")
    print(f"Saved summary table : {OUT_CSV}")
    print(f"Saved route figures : {ROUTES_DIR}/")

    cols = [
        "grown_id", "vina_mean", "herg_consensus", "sa_score",
        "retro_solved", "retro_n_steps", "retro_top_score",
        "retro_n_precursors_in_stock", "retro_n_precursors_missing",
    ]
    print("\n--- Retrosynthesis Summary ---")
    print(out_df[cols].to_string(index=False))

if __name__ == "__main__":
    main()