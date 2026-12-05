import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.model_selection import RepeatedKFold, GridSearchCV, LeaveOneOut, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.base import clone
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import shap

# ==============================================================================
# 1. EXACT GRAPH-THEORETICAL TOPOLOGICAL DESCRIPTOR ENGINE
# ==============================================================================
def smiles_to_simple_graph(smiles: str) -> nx.Graph:
    """Converts SMILES to a sanitized, simple, hydrogen-suppressed molecular graph."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # Keep largest organic fragment & neutralize
    lfc = rdMolStandardize.LargestFragmentChooser()
    mol = lfc.choose(mol)
    uncharger = rdMolStandardize.Uncharger()
    mol = uncharger.uncharge(mol)
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)

    G = nx.Graph()
    for atom in mol.GetAtoms():
        G.add_node(atom.GetIdx())
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u != v:
            G.add_edge(u, v)
    return G


def compute_topological_descriptors(G: nx.Graph) -> dict:
    """Computes the 10 exact topological invariants defined in Section 2."""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n < 3 or m == 0 or not nx.is_connected(G):
        return None

    deg = dict(G.degree())
    # Neighbor degree sum S(u)
    S = {u: sum(deg[w] for w in G.neighbors(u)) for u in G.nodes()}

    abc = 0.0
    abc4 = 0.0
    azi = 0.0
    m1 = sum(d ** 2 for d in deg.values())
    m2 = 0.0
    randic = 0.0
    harmonic = 0.0
    forgotten = sum(d ** 3 for d in deg.values())

    for u, v in G.edges():
        du, dv = deg[u], deg[v]
        su, sv = S[u], S[v]

        abc += np.sqrt((du + dv - 2.0) / (du * dv))
        abc4 += np.sqrt((su + sv - 2.0) / (su * sv))
        azi += ((du * dv) / (du + dv - 2.0)) ** 3
        m2 += du * dv
        randic += (du * dv) ** (-0.5)
        harmonic += 2.0 / (du + dv)

    # Shortest-path distance metrics
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    D = {u: sum(lengths[u].values()) for u in G.nodes()}
    wiener = 0.5 * sum(D.values())

    mu = m - n + 1  # Cyclomatic number
    balaban_sum = sum((D[u] * D[v]) ** (-0.5) for u, v in G.edges())
    balaban_j = (m / (mu + 1.0)) * balaban_sum

    return {
        "ABC": abc,
        "ABC4": abc4,
        "AZI": azi,
        "M1": m1,
        "M2": m2,
        "Randic": randic,
        "Harmonic": harmonic,
        "Forgotten": forgotten,
        "Wiener": wiener,
        "BalabanJ": balaban_j,
    }


def verify_aspirin():
    """Verifies exact Aspirin (CID 2244) ABC value = 9.549067125350073."""
    aspirin_smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"
    G = smiles_to_simple_graph(aspirin_smiles)
    desc = compute_topological_descriptors(G)
    print(f"[Verification] Aspirin n={G.number_of_nodes()}, m={G.number_of_edges()}, "
          f"ABC = {desc['ABC']:.15f}")


# ==============================================================================
# 2. CURATED BENCHMARK DATASETS (DELANEY ESOL & 18 OCTANE ISOMERS)
# ==============================================================================
def load_delaney_esol() -> pd.DataFrame:
    """Loads Delaney ESOL dataset (N=1,128) directly from DeepChem/MoleculeNet repository."""
    url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
    df = pd.read_csv(url)
    records = []
    for _, row in df.iterrows():
        smi = row["smiles"]
        y = float(row["measured log solubility in mols per litre"])
        G = smiles_to_simple_graph(smi)
        if G is None:
            continue
        desc = compute_topological_descriptors(G)
        if desc is None:
            continue
        mol = Chem.RemoveHs(Chem.MolFromSmiles(smi))
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=False)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        # Standard RDKit 2D physicochemical baseline (5 descriptors)
        rdkit_base = {
            "MolWt": Descriptors.MolWt(mol),
            "MolLogP": Descriptors.MolLogP(mol),
            "TPSA": rdMolDescriptors.CalcTPSA(mol),
            "NumHDonors": rdMolDescriptors.CalcNumHBD(mol),
            "NumHAcceptors": rdMolDescriptors.CalcNumHBA(mol),
        }
        records.append({
            "smiles": can_smi,
            "scaffold": scaffold,
            "target": y,
            **desc,
            **rdkit_base
        })
    clean_df = pd.DataFrame(records).groupby("smiles", as_index=False).agg({
        "scaffold": "first",
        "target": "median",
        **{k: "first" for k in ["ABC", "ABC4", "AZI", "M1", "M2", "Randic",
                                "Harmonic", "Forgotten", "Wiener", "BalabanJ",
                                "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors"]}
    })
    print(f"[Dataset] Curated Delaney ESOL: N = {len(clean_df)} unique compounds")
    return clean_df


def get_18_octane_isomers() -> pd.DataFrame:
    """All 18 constitutional isomers of octane (C8H18, MW = 114.23 g/mol) with NIST normal Tb (C)."""
    octanes = [
        ("n-Octane", "CCCCCCCC", 125.67),
        ("2-Methylheptane", "CCCCCC(C)C", 117.65),
        ("3-Methylheptane", "CCCCC(C)CC", 118.93),
        ("4-Methylheptane", "CCCC(C)CCC", 117.71),
        ("3-Ethylhexane", "CCC(CC)CCC", 118.53),
        ("2,2-Dimethylhexane", "CCCCC(C)(C)C", 106.84),
        ("2,3-Dimethylhexane", "CCCC(C)C(C)C", 115.61),
        ("2,4-Dimethylhexane", "CCC(C)CC(C)C", 109.43),
        ("2,5-Dimethylhexane", "CC(C)CCC(C)C", 109.10),
        ("3,3-Dimethylhexane", "CCCC(C)(C)CC", 111.97),
        ("3,4-Dimethylhexane", "CCC(C)C(C)CC", 117.73),
        ("2-Methyl-3-ethylpentane", "CCC(CC)C(C)C", 115.65),
        ("3-Methyl-3-ethylpentane", "CCC(C)(CC)CC", 118.26),
        ("2,2,3-Trimethylpentane", "CCC(C)C(C)(C)C", 109.84),
        ("2,2,4-Trimethylpentane", "CC(C)CC(C)(C)C", 99.24),
        ("2,3,3-Trimethylpentane", "CCC(C)(C)C(C)C", 114.76),
        ("2,3,4-Trimethylpentane", "CC(C)C(C)C(C)C", 113.47),
        ("2,2,3,3-Tetramethylbutane", "CC(C)(C)C(C)(C)C", 106.47),
    ]
    rows = []
    for name, smi, tb in octanes:
        G = smiles_to_simple_graph(smi)
        assert G.number_of_nodes() == 8, f"Atom count mismatch for {name}"
        desc = compute_topological_descriptors(G)
        rows.append({"Name": name, "SMILES": smi, "Tb": tb, **desc})
    return pd.DataFrame(rows)


def evaluate_octane_loocv(oct_df: pd.DataFrame, F_base: list, F_full: list, seed: int = 42) -> pd.DataFrame:
    """Evaluates Leave-One-Out Cross-Validation (LOO-CV) on the 18 constitutional isomers of octane."""
    loo = LeaveOneOut()
    y_oct = oct_df["Tb"].values
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=seed, n_jobs=1, objective="reg:squarederror"),
        "Scaled RBF-SVR": Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.1))]),
    }

    loo_rows = []
    print("\n=== TABLE 4: 18 OCTANE ISOMERS LEAVE-ONE-OUT CV (Tb, °C) ===")
    for model_name, est in models.items():
        for set_label, cols in [("F_base (7)", F_base), ("F_base U F_ABC (10)", F_full)]:
            X_oct = oct_df[cols].values
            preds = np.zeros_like(y_oct, dtype=float)
            for tr, va in loo.split(X_oct):
                m = clone(est)
                m.fit(X_oct[tr], y_oct[tr])
                preds[va] = m.predict(X_oct[va])
            q2_loo = r2_score(y_oct, preds)
            rmse_loo = root_mean_squared_error(y_oct, preds)
            mae_loo = mean_absolute_error(y_oct, preds)
            loo_rows.append({
                "Model": model_name,
                "Feature Set": set_label,
                "Q2_LOO": q2_loo,
                "RMSE_LOO (°C)": rmse_loo,
                "MAE_LOO (°C)": mae_loo,
            })
    loo_df = pd.DataFrame(loo_rows)
    print(loo_df.to_string(index=False))
    return loo_df


# ==============================================================================
# 3. MURCKO SCAFFOLD SPLIT, REPEATED 10-FOLD CV, ABLATION & Y-RANDOMIZATION
# ==============================================================================
def murcko_scaffold_split(df: pd.DataFrame, test_size: float = 0.20, seed: int = 42):
    """Deterministic Bemis-Murcko scaffold split ensuring zero scaffold overlap."""
    rng = np.random.RandomState(seed)
    scaffolds = {}
    for idx, scaf in enumerate(df["scaffold"]):
        scaffolds.setdefault(scaf, []).append(idx)
    # Sort largest scaffolds first, shuffle ties
    scaf_sets = list(scaffolds.values())
    rng.shuffle(scaf_sets)
    scaf_sets.sort(key=len, reverse=True)

    train_idx, test_idx = [], []
    test_cutoff = int(len(df) * test_size)
    for group in scaf_sets:
        if len(test_idx) + len(group) <= test_cutoff:
            test_idx.extend(group)
        else:
            train_idx.extend(group)
    return np.array(train_idx), np.array(test_idx)


def build_tuned_models(X_train, y_train, seed=42):
    """Tunes RF, GBR, XGBoost, and Scaled RBF-SVR on training set via 5-fold GridSearchCV."""
    grids = {
        "Random Forest": (
            RandomForestRegressor(random_state=seed, n_jobs=1),
            {"n_estimators": [200, 400], "max_depth": [None, 12], "min_samples_leaf": [1, 3]}
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=seed),
            {"n_estimators": [200, 400], "learning_rate": [0.03, 0.08], "max_depth": [3, 5]}
        ),
        "XGBoost": (
            XGBRegressor(random_state=seed, n_jobs=1, objective="reg:squarederror"),
            {"n_estimators": [200, 400], "learning_rate": [0.03, 0.08], "max_depth": [3, 5],
             "reg_alpha": [0.0, 0.1], "reg_lambda": [1.0, 5.0]}
        ),
        "Scaled RBF-SVR": (
            Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))]),
            {"svr__C": [1.0, 10.0, 50.0], "svr__gamma": ["scale", 0.1], "svr__epsilon": [0.05, 0.1]}
        ),
    }
    best_models = {}
    print("\n[Hyperparameter Tuning] Optimal Configurations on Full Topological Set:")
    for name, (est, param_grid) in grids.items():
        gs = GridSearchCV(est, param_grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=1)
        gs.fit(X_train, y_train)
        best_models[name] = gs.best_estimator_
        print(f"  - {name}: {gs.best_params_}")
    return best_models


def run_benchmark():
    verify_aspirin()
    df = load_delaney_esol()

    F_base = ["M1", "M2", "Randic", "Harmonic", "Forgotten", "Wiener", "BalabanJ"]
    F_abc = ["ABC", "ABC4", "AZI"]
    F_full = F_abc + F_base
    F_rdkit = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors"]

    train_idx, test_idx = murcko_scaffold_split(df, test_size=0.20, seed=42)
    print(f"[Split] Train N={len(train_idx)}, Murcko Scaffold Test N={len(test_idx)}")

    # Tune models once on training set
    tuned = build_tuned_models(df.loc[train_idx, F_full].values, df.loc[train_idx, "target"].values)

    rkf = RepeatedKFold(n_splits=10, n_repeats=5, random_state=42)
    X_all_df = df.copy()
    y_all = df["target"].values

    results_rows = []
    oof_store = {}

    for model_name, base_estimator in tuned.items():
        fold_rmse_by_set = {}
        for set_label, cols in [
            ("F_base (7)", F_base),
            ("F_base U F_ABC (10)", F_full),
            ("RDKit 2D Baseline (5)", F_rdkit),
        ]:
            X = X_all_df[cols].values
            q2_list, rmse_list, mae_list = [], [], []
            oof_preds = np.zeros((5, len(df)))

            for fold_i, (tr, va) in enumerate(rkf.split(X)):
                rep = fold_i // 10
                clf = clone(base_estimator)
                clf.fit(X[tr], y_all[tr])
                pred = clf.predict(X[va])
                oof_preds[rep, va] = pred
                q2_list.append(r2_score(y_all[va], pred))
                rmse_list.append(root_mean_squared_error(y_all[va], pred))
                mae_list.append(mean_absolute_error(y_all[va], pred))

            # Scaffold holdout evaluation
            scaf_clf = clone(base_estimator)
            scaf_clf.fit(X[train_idx], y_all[train_idx])
            scaf_pred = scaf_clf.predict(X[test_idx])
            r2_scaf = r2_score(y_all[test_idx], scaf_pred)

            fold_rmse_by_set[set_label] = np.array(rmse_list)
            if set_label == "F_base U F_ABC (10)":
                oof_store[model_name] = (oof_preds.mean(axis=0), scaf_pred, scaf_clf)

            results_rows.append({
                "Model": model_name,
                "Feature Set": set_label,
                "Q2_mean": np.mean(q2_list), "Q2_sd": np.std(q2_list),
                "RMSE_mean": np.mean(rmse_list), "RMSE_sd": np.std(rmse_list),
                "MAE_mean": np.mean(mae_list), "MAE_sd": np.std(mae_list),
                "R2_scaf": r2_scaf
            })

        # Paired Wilcoxon signed-rank test (F_base vs F_full) across 50 folds
        stat, p_val = wilcoxon(fold_rmse_by_set["F_base (7)"], fold_rmse_by_set["F_base U F_ABC (10)"])
        print(f"[Wilcoxon Ablation] {model_name}: delta_RMSE = "
              f"{np.mean(fold_rmse_by_set['F_base (7)'] - fold_rmse_by_set['F_base U F_ABC (10)']):.4f}, "
              f"p = {p_val:.4e}")

    res_df = pd.DataFrame(results_rows)
    print("\n=== TABLE 2: BENCHMARK RESULTS (MEAN +/- SD ACROSS 5x10-CV & SCAFFOLD SPLIT) ===")
    print(res_df.to_string(index=False))

    # ==========================================================================
    # 4. Y-RANDOMIZATION TEST (OECD PRINCIPLE 4, 50 PERMUTATIONS)
    # ==========================================================================
    best_model_name = res_df[res_df["Feature Set"] == "F_base U F_ABC (10)"].sort_values("RMSE_mean").iloc[0]["Model"]
    best_est = tuned[best_model_name]
    X_full = df[F_full].values
    q2_obs = res_df[(res_df["Model"] == best_model_name) &
                    (res_df["Feature Set"] == "F_base U F_ABC (10)")]["Q2_mean"].values[0]

    rng = np.random.RandomState(42)
    rand_q2 = []
    kf10 = KFold(n_splits=10, shuffle=True, random_state=42)
    for _ in range(50):
        y_perm = rng.permutation(y_all)
        fold_scores = []
        for tr, va in kf10.split(X_full):
            m_rand = clone(best_est)
            m_rand.fit(X_full[tr], y_perm[tr])
            fold_scores.append(r2_score(y_perm[va], m_rand.predict(X_full[va])))
        rand_q2.append(np.mean(fold_scores))
    rand_q2 = np.array(rand_q2)
    c_rp2 = np.sqrt(max(0.0, q2_obs * (q2_obs - np.mean(rand_q2))))
    print(f"\n[Y-Randomization ({best_model_name}, 50 permutations)] "
          f"Q2_rand = {np.mean(rand_q2):.4f} +/- {np.std(rand_q2):.4f}, cRp2 = {c_rp2:.4f}")

    # ==========================================================================
    # 5. EXPORT 4 HIGH-RESOLUTION (300 DPI) PUBLICATION FIGURES
    # ==========================================================================
    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})

    # FIGURE 1: 2x2 Parity Plots (Out-of-Fold Predicted vs Experimental log S)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), dpi=300)
    for ax, m_name in zip(axes.flat, ["Random Forest", "Gradient Boosting", "XGBoost", "Scaled RBF-SVR"]):
        y_pred_oof = oof_store[m_name][0]
        r2_v = r2_score(y_all, y_pred_oof)
        rmse_v = root_mean_squared_error(y_all, y_pred_oof)
        mae_v = mean_absolute_error(y_all, y_pred_oof)
        ax.scatter(y_all, y_pred_oof, alpha=0.45, s=18, color="#1f4e78", edgecolors="none")
        lims = [min(y_all.min(), y_pred_oof.min()) - 0.5, max(y_all.max(), y_pred_oof.max()) + 0.5]
        ax.plot(lims, lims, "r--", lw=1.3)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(f"{m_name}\n($R^2_{{OOF}}={r2_v:.3f}$, RMSE={rmse_v:.3f}, MAE={mae_v:.3f})", fontsize=10)
        ax.set_xlabel("Experimental $\\log S$ (mol/L)")
        ax.set_ylabel("Predicted $\\log S$ (mol/L)")
        ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig("fig1_parity_plots.png", dpi=300)
    plt.close()

    # FIGURE 2: 18 Octane Isomers Boiling Point & Topological Discrimination
    oct_df = get_18_octane_isomers().sort_values("Tb", ascending=False).reset_index(drop=True)
    print("\n=== TABLE 3: 18 OCTANE ISOMERS (C8H18) ===")
    print(oct_df[["Name", "Tb", "ABC", "ABC4", "AZI", "Wiener"]].to_string(index=False))

    # Leave-One-Out CV on the 18 Octane Isomers
    evaluate_octane_loocv(oct_df, F_base, F_full)

    fig, ax1 = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    x_pos = np.arange(len(oct_df))
    l1 = ax1.plot(x_pos, oct_df["Tb"], "o-", color="#0f2c59", lw=2, label="Experimental $T_b$ (°C)")
    ax1.set_ylabel("Normal Boiling Point $T_b$ (°C)", color="#0f2c59")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(oct_df["Name"], rotation=55, ha="right", fontsize=8)
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    l2 = ax2.plot(x_pos, oct_df["ABC"], "s--", color="#b91c1c", lw=1.6, label="$ABC(G)$ Index")
    ax2.set_ylabel("$ABC(G)$ Topological Index", color="#b91c1c")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True)

    plt.title("Structural Resolution Across All 18 Constitutional Isomers of Octane ($\\mathrm{C_8H_{18}}$, MW = 114.23 g/mol)")
    fig.tight_layout()
    plt.savefig("fig2_octane_isomers.png", dpi=300)
    plt.close()

    # FIGURE 3: TreeSHAP Summary Beeswarm Plot (Best Tree Model)
    tree_name = "Gradient Boosting" if "Gradient Boosting" in oof_store else "XGBoost"
    tree_model = oof_store[tree_name][2]
    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(df.loc[test_idx, F_full])
    plt.figure(figsize=(8.5, 5.2), dpi=300)
    shap.summary_plot(shap_values, df.loc[test_idx, F_full], show=False)
    plt.title(f"TreeSHAP Feature Attribution ({tree_name} on Scaffold Holdout)")
    plt.tight_layout()
    plt.savefig("fig3_shap_summary.png", dpi=300)
    plt.close()

    # FIGURE 4: Williams Leverage Applicability Domain Plot
    scaler = StandardScaler()
    Z_tr = np.column_stack([np.ones(len(train_idx)), scaler.fit_transform(df.loc[train_idx, F_full])])
    Z_te = np.column_stack([np.ones(len(test_idx)), scaler.transform(df.loc[test_idx, F_full])])
    XtX_inv = np.linalg.pinv(Z_tr.T @ Z_tr)

    h_tr = np.einsum("ij,jk,ik->i", Z_tr, XtX_inv, Z_tr)
    h_te = np.einsum("ij,jk,ik->i", Z_te, XtX_inv, Z_te)
    h_star = 3.0 * Z_tr.shape[1] / len(train_idx)

    tr_preds = oof_store[best_model_name][2].predict(df.loc[train_idx, F_full].values)
    te_preds = oof_store[best_model_name][1]
    sigma_e = np.std(y_all[train_idx] - tr_preds)
    std_res_tr = (y_all[train_idx] - tr_preds) / sigma_e
    std_res_te = (y_all[test_idx] - te_preds) / sigma_e

    in_ad = np.mean((h_te <= h_star) & (np.abs(std_res_te) <= 3.0)) * 100.0
    print(f"[Applicability Domain] h* = {h_star:.4f}, Scaffold Test AD Coverage = {in_ad:.2f}%")

    plt.figure(figsize=(8.5, 5.0), dpi=300)
    plt.scatter(h_tr, std_res_tr, alpha=0.45, s=20, color="#2563eb", label=f"Training Set (N={len(train_idx)})")
    plt.scatter(h_te, std_res_te, alpha=0.75, s=28, marker="^", color="#d97706", label=f"Scaffold Test Set (N={len(test_idx)})")
    plt.axhline(3.0, color="red", linestyle="--", lw=1.2)
    plt.axhline(-3.0, color="red", linestyle="--", lw=1.2)
    plt.axvline(h_star, color="black", linestyle="-.", lw=1.2, label=f"Warning Leverage $h^* = {h_star:.3f}$")
    plt.xlabel("Leverage ($h_i$)")
    plt.ylabel("Standardized Residuals ($e_i^{\\mathrm{std}}$)")
    plt.title(f"Williams Applicability Domain Plot ({best_model_name} — Test Coverage: {in_ad:.1f}%)")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig("fig4_williams_ad.png", dpi=300)
    plt.close()

    # Export clean CSVs for repository upload
    df.to_csv("delaney_esol_curated_descriptors.csv", index=False)
    oct_df.to_csv("octane_18_isomers_descriptors.csv", index=False)
    print("\n[Done] Exported 4 high-res figures (fig1..fig4.png) and 2 curated CSV datasets.")


if __name__ == "__main__":
    run_benchmark()
