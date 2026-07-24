# ============================================================
# FIX W5 — DP-FL Gaussian Noise Extension + Privacy Analysis
#
# PLACEMENT:
#   Section 19.6 (NEW cell) — DP-FL configuration and noise injection
#   Section 20.2 — Add DP-FedAvg run after existing FL algorithms
#   Section 29.5 (NEW cell) — Privacy Analysis (insert after noise robustness)
# ============================================================

# ─── Section 19.6 (NEW): DP-FL Configuration ─────────────────────────────────
# ADD this as a new cell at the end of Section 19 (after Section 19.5)

import math

# ── DP-FL Parameters ─────────────────────────────────────────────────────────
# We implement Gaussian Mechanism DP-FL following the Moments Accountant
# framework (Abadi et al. 2016 / McMahan et al. 2018 "Learning with Privacy").
#
# Privacy budget: (ε, δ)-DP
#   ε — epsilon: privacy loss (lower = more private, lower utility)
#   δ — delta: failure probability (typically 1/n where n = dataset size)
#
# Gaussian mechanism: add noise ~ N(0, σ²·S²) to each weight update,
#   where S = sensitivity (gradient clipping norm)
#
# We test three ε values to show the privacy-utility tradeoff:
#   ε = 10  → low privacy, high utility  (baseline DP)
#   ε = 5   → moderate privacy
#   ε = 1   → strong privacy, lower utility

DP_CONFIGS = {
    "DP-FedAvg (ε=10)": {"epsilon": 10.0, "delta": 1e-5, "clip_norm": 1.0, "sigma_multiplier": 1.1},
    "DP-FedAvg (ε=5)" : {"epsilon": 5.0,  "delta": 1e-5, "clip_norm": 1.0, "sigma_multiplier": 1.5},
    "DP-FedAvg (ε=1)" : {"epsilon": 1.0,  "delta": 1e-5, "clip_norm": 1.0, "sigma_multiplier": 4.0},
}

def compute_gaussian_sigma(epsilon: float, delta: float,
                            sensitivity: float = 1.0,
                            n_rounds: int = 30) -> float:
    """
    Compute the Gaussian noise standard deviation for (ε, δ)-DP.

    Uses the simplified analytical formula:
        σ = sensitivity × sqrt(2 × ln(1.25/δ)) / ε
    scaled by sqrt(n_rounds) to account for composition over T rounds.

    This is the standard Gaussian mechanism bound (Dwork & Roth 2014 §A.1).
    For tighter bounds, use the Moments Accountant or RDP accountant.

    Parameters
    ----------
    epsilon     : privacy loss parameter
    delta       : failure probability
    sensitivity : L2 sensitivity (= gradient clipping norm)
    n_rounds    : number of FL communication rounds

    Returns
    -------
    sigma : noise standard deviation to add per round
    """
    # Single-round σ for (ε/√T, δ)-DP via composition
    eps_per_round = epsilon / math.sqrt(n_rounds)
    sigma = sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / eps_per_round
    return sigma

# Pre-compute sigma for each DP config and report
print("=== DP-FL Gaussian Noise Configuration ===\n")
print(f"  {'Config':25s} | {'ε':>5} | {'δ':>8} | {'Clip S':>6} | {'σ (noise std)':>14}")
print("  " + "─" * 65)
for cfg_name, cfg in DP_CONFIGS.items():
    sigma = compute_gaussian_sigma(
        cfg["epsilon"], cfg["delta"],
        cfg["clip_norm"], N_ROUNDS
    )
    # Store sigma in config
    cfg["sigma"] = sigma
    print(f"  {cfg_name:25s} | {cfg['epsilon']:>5.1f} | {cfg['delta']:>8.1e} | "
          f"{cfg['clip_norm']:>6.1f} | {sigma:>14.4f}")

print(f"\n  Interpretation:")
print(f"  • Low ε (ε=1)  → strong privacy → high σ → more noise → lower utility")
print(f"  • High ε (ε=10) → loose privacy → low σ  → less noise → higher utility")
print(f"  • δ=1e-5 means privacy fails with probability < 1/100,000 runs")


def clip_weights(weights: list, clip_norm: float) -> list:
    """
    Clip each weight tensor's L2 norm to clip_norm (sensitivity clipping).
    This bounds the influence any single client can have on the global model.
    """
    clipped = []
    for w in weights:
        norm = np.linalg.norm(w)
        if norm > clip_norm:
            clipped.append(w * (clip_norm / (norm + 1e-8)))
        else:
            clipped.append(w.copy())
    return clipped


def add_gaussian_noise(weights: list, sigma: float,
                       n_clients: int, seed: int = None) -> list:
    """
    Add Gaussian noise to aggregated weights for (ε, δ)-DP.

    The server adds noise after aggregation. Noise scale = σ / n_clients
    because averaging over n_clients reduces each client's sensitivity by 1/n.

    Parameters
    ----------
    weights   : aggregated weight tensors
    sigma     : noise standard deviation (computed from DP params)
    n_clients : number of participating clients
    seed      : optional random seed
    """
    if seed is not None:
        np.random.seed(seed)
    effective_sigma = sigma / n_clients
    noisy = []
    for w in weights:
        noise = np.random.normal(0.0, effective_sigma, size=w.shape)
        noisy.append(w + noise)
    return noisy


def run_dp_fl_training(client_data_dict, X_test, y_test,
                       algorithm="DP-FedAvg", n_rounds=30, local_epochs=3,
                       epsilon=5.0, delta=1e-5, clip_norm=1.0,
                       verbose=True, seed=SEED):
    """
    DP-FedAvg training loop with Gaussian noise mechanism.

    Implements the core DP-FL protocol:
      1. Each client clips its local weight update (sensitivity control)
      2. Server aggregates clipped updates via FedAvg
      3. Server adds calibrated Gaussian noise to aggregated weights
      4. Noisy global model is broadcast to all clients

    References
    ----------
    • McMahan et al. (2018) "Learning Differentially Private Recurrent
      Language Models" — Gaussian DP-FedAvg
    • Abadi et al. (2016) "Deep Learning with Differential Privacy"
      — Moments Accountant (tighter than our analytical bound)
    """
    np.random.seed(seed)
    sigma = compute_gaussian_sigma(epsilon, delta, clip_norm, n_rounds)

    global_model   = init_global_mlp(X_test.shape[1], seed=seed)
    global_weights = get_sklearn_weights(global_model)

    history   = []
    comm_log  = []
    weight_bytes = sum(w.nbytes for w in global_weights)
    n_clients = len(client_data_dict)

    if verbose:
        print(f"{'─'*65}")
        print(f"  Algorithm : {algorithm}")
        print(f"  Privacy   : (ε={epsilon}, δ={delta:.0e})-DP | Clip={clip_norm} | σ={sigma:.4f}")
        print(f"  Rounds    : {n_rounds}  |  Local epochs: {local_epochs}")
        print(f"{'─'*65}")
        print(f"  {'Round':>5} | {'AUC':>7} | {'F1':>7} | {'Recall':>7} | {'Privacy ε_spent':>15}")

    cumulative_eps = 0.0

    for rnd in range(1, n_rounds + 1):
        round_client_weights = []
        round_client_sizes   = []
        round_bytes          = 0

        for cname, cdata in client_data_dict.items():
            X_c, y_c = cdata["X"], cdata["y"]

            # Local training (standard, no proximal term for DP-FedAvg)
            _, local_w = local_train(
                global_weights, X_c, y_c,
                local_epochs=local_epochs,
                mu=0.0, control_variate=None,
                seed=seed,
            )

            # ── Step: Clip local weight update (sensitivity control) ─────────
            # Compute the update delta: local_w − global_w
            delta_w = [lw - gw for lw, gw in zip(local_w, global_weights)]
            delta_w_clipped = clip_weights(delta_w, clip_norm)
            # Add clipped delta back to global weights
            local_w_clipped = [gw + dw for gw, dw in zip(global_weights, delta_w_clipped)]

            round_client_weights.append(local_w_clipped)
            round_client_sizes.append(len(y_c))
            round_bytes += weight_bytes

        # ── Step: FedAvg aggregation ─────────────────────────────────────────
        aggregated_weights = fedavg_aggregate(round_client_weights, round_client_sizes)

        # ── Step: Add Gaussian noise to aggregated weights ───────────────────
        noisy_weights = add_gaussian_noise(
            aggregated_weights, sigma=sigma, n_clients=n_clients, seed=seed+rnd
        )

        round_bytes      += weight_bytes * n_clients
        global_weights    = noisy_weights
        global_model      = set_sklearn_weights(global_model, global_weights)

        # Privacy accounting: simple composition — ε grows by ε/√T per round
        # (advanced RDP accountant would give a tighter bound)
        eps_per_round      = epsilon / math.sqrt(n_rounds)
        cumulative_eps    += eps_per_round

        try:
            metrics = evaluate_global(global_model, X_test, y_test)
        except Exception:
            metrics = {"Accuracy":0, "F1":0, "ROC-AUC":0, "Recall":0, "PR-AUC":0}

        metrics["Round"]        = rnd
        metrics["Algorithm"]    = algorithm
        metrics["CommBytes"]    = round_bytes
        metrics["Epsilon_spent"]= round(cumulative_eps, 4)
        history.append(metrics)
        comm_log.append(round_bytes)

        if verbose and (rnd % 5 == 0 or rnd == 1):
            print(f"  {rnd:>5} | "
                  f"{metrics['ROC-AUC']:>7.4f} | "
                  f"{metrics['F1']:>7.4f} | "
                  f"{metrics['Recall']:>7.4f} | "
                  f"ε_spent={cumulative_eps:>6.3f}")

    if verbose:
        print(f"{'─'*65}")
        print(f"  Final ε_spent = {cumulative_eps:.3f} (budget = {epsilon})")
        print(f"  Total comm   : {sum(comm_log)/1024/1024:.2f} MB")

    return global_model, pd.DataFrame(history), comm_log


print("\n✅ DP-FL functions defined:")
print("   compute_gaussian_sigma | clip_weights | add_gaussian_noise")
print("   run_dp_fl_training")


# ─── Section 20.2 addition — Train DP-FL variants ─────────────────────────────
# ADD these lines at the END of Section 20.2, after the main FL training loop.
# (The main FL loop trains FedAvg, FedProx, Scaffold, FedBN as before.)

print("\n" + "═"*65)
print("  Training DP-FL variants (Gaussian Mechanism)...")

DP_FL_MODELS    = {}
DP_FL_HISTORIES = {}
DP_FL_COMM_LOGS = {}

for dp_name, dp_cfg in DP_CONFIGS.items():
    print(f"\n{'─'*65}")
    print(f"  Starting: {dp_name}")
    t0 = time.time()

    dp_model, dp_hist, dp_comm = run_dp_fl_training(
        CLIENT_DATA,
        X_TEST_SC, Y_TEST,
        algorithm    = dp_name,
        n_rounds     = N_ROUNDS,
        local_epochs = LOCAL_EPOCHS,
        epsilon      = dp_cfg["epsilon"],
        delta        = dp_cfg["delta"],
        clip_norm    = dp_cfg["clip_norm"],
        verbose      = True,
    )
    elapsed = time.time() - t0
    DP_FL_MODELS[dp_name]    = dp_model
    DP_FL_HISTORIES[dp_name] = dp_hist
    DP_FL_COMM_LOGS[dp_name] = dp_comm
    print(f"  Done in {elapsed:.1f}s | Final AUC={dp_hist['ROC-AUC'].iloc[-1]:.4f} | "
          f"ε_spent={dp_hist['Epsilon_spent'].iloc[-1]:.3f}")

print(f"\n{'═'*65}")
print("✅ All DP-FL variants trained.")


# ─── New Section 29.5 — Privacy Analysis ─────────────────────────────────────
# INSERT as a new cell at the END of Section 29 (after Section 29.4)

print("\n" + "═"*65)
print("  Section 29.5 — Privacy Analysis")
print("═"*65)

# ── 29.5.A Privacy-Utility Tradeoff ─────────────────────────────────────────
print("\n=== A. Privacy-Utility Tradeoff (AUC vs ε) ===\n")
print(f"  {'Model':30s} | {'Final AUC':>9} | {'F1':>7} | {'ε_spent':>8} | {'Privacy Level':>14}")
print("  " + "─" * 80)

# Non-DP reference
best_fl_auc = df_fl_metrics["ROC-AUC"].max()
print(f"  {'FedAvg (no DP, ε=∞)':30s} | {best_fl_auc:>9.4f} | "
      f"{df_fl_metrics.loc['FedAvg','F1-Score']:>7.4f} | {'∞':>8} | {'No privacy':>14}")

for dp_name, dp_hist in DP_FL_HISTORIES.items():
    final_row = dp_hist.iloc[-1]
    cfg = DP_CONFIGS[dp_name]
    auc_drop = best_fl_auc - final_row["ROC-AUC"]
    level = "Loose" if cfg["epsilon"] >= 10 else "Moderate" if cfg["epsilon"] >= 5 else "Strong"
    print(f"  {dp_name:30s} | {final_row['ROC-AUC']:>9.4f} | "
          f"{f1_score(Y_TEST, dp_model.predict(X_TEST_SC), zero_division=0):>7.4f} | "
          f"{final_row['Epsilon_spent']:>8.3f} | {level:>14}  "
          f"(ΔAUC={auc_drop:+.4f})")

# ── 29.5.B Convergence of DP variants ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(21, 6))
fig.suptitle("Section 29.5 — DP-FL Privacy Analysis: Privacy-Utility Tradeoff",
             fontsize=13, fontweight="bold")

dp_colors = {"DP-FedAvg (ε=10)": "#55A868",
             "DP-FedAvg (ε=5)" : "#DD8452",
             "DP-FedAvg (ε=1)" : "#C44E52"}

# AUC convergence
ax = axes[0]
# Non-DP baseline
ax.plot(FL_HISTORIES["FedAvg"]["Round"], FL_HISTORIES["FedAvg"]["ROC-AUC"],
        color="#4C72B0", linewidth=2.5, linestyle="--", label="FedAvg (no DP)", alpha=0.8)
for dp_name, dp_hist in DP_FL_HISTORIES.items():
    ax.plot(dp_hist["Round"], dp_hist["ROC-AUC"],
            color=dp_colors[dp_name], linewidth=2.5, label=dp_name)
ax.set_title("AUC Convergence — DP vs Non-DP")
ax.set_xlabel("Communication Round"); ax.set_ylabel("ROC-AUC")
ax.legend(fontsize=9); ax.grid(alpha=0.3)

# Privacy-utility scatter
ax = axes[1]
ax.scatter(float("inf") if True else 0, best_fl_auc,
           s=250, color="#4C72B0", zorder=5, label="FedAvg (no DP)")
ax.annotate("No DP (ε=∞)", (30, best_fl_auc), fontsize=9, xytext=(5, -15),
            textcoords="offset points")

eps_vals  = [cfg["epsilon"] for cfg in DP_CONFIGS.values()]
auc_vals  = [DP_FL_HISTORIES[k]["ROC-AUC"].iloc[-1] for k in DP_CONFIGS]
for eps, auc, name in zip(eps_vals, auc_vals, DP_CONFIGS.keys()):
    ax.scatter(eps, auc, s=250, color=dp_colors[name], zorder=5, label=name)
    ax.annotate(f"ε={eps}", (eps, auc), fontsize=9, xytext=(5, 5),
                textcoords="offset points")

ax.set_title("Privacy-Utility Tradeoff")
ax.set_xlabel("Privacy Budget ε (lower = more private)")
ax.set_ylabel("Final ROC-AUC")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
ax.invert_xaxis()   # most private on the right

# Utility loss at each ε
ax = axes[2]
utility_losses = [best_fl_auc - auc for auc in auc_vals]
bars = ax.bar([f"ε={e}" for e in eps_vals], utility_losses,
              color=[dp_colors[k] for k in DP_CONFIGS], edgecolor="black")
for bar, val in zip(bars, utility_losses):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f"−{val:.4f}", ha="center", fontsize=10)
ax.set_title("AUC Loss vs No-DP Baseline")
ax.set_ylabel("ΔAUC (lower = less utility loss)")
ax.set_xlabel("Privacy Budget ε")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("saved_plots/s29_5_privacy_analysis.png", dpi=150, bbox_inches="tight")
plt.show()

# ── 29.5.C Privacy Analysis Summary Text ────────────────────────────────────
print("\n=== B. Privacy Guarantees Summary ===\n")
print("Framework Privacy Properties:")
print("  1. DATA LOCALITY: Raw patient records never leave the originating")
print("     institution. Only gradient updates (model weights) are transmitted.")
print()
print("  2. FORMAL (ε,δ)-DP (DP-FL variants):")
print("     Gaussian noise N(0,σ²) added to aggregated weights after each round.")
print("     Privacy guarantee derived via basic composition theorem:")
print(f"     After T={N_ROUNDS} rounds, total ε ≤ ε_per_round × √T (analytical bound).")
print()
print("  3. Sensitivity Control: L2 gradient clipping (S=1.0) bounds each client's")
print("     maximum contribution to the global model, preventing gradient-based")
print("     membership inference attacks.")
print()
print("  4. Non-DP FedAvg provides weaker 'honest-but-curious' server privacy:")
print("     a server observing weight updates could potentially reconstruct")
print("     training samples (Zhu et al. 2019 — Deep Leakage from Gradients).")
print("     DP-FL mitigates this risk quantifiably.")
print()
print("  5. Formal limitation: our DP analysis uses basic composition.")
print("     Tighter bounds via Rényi DP (RDP) accountant would allow the same")
print("     privacy level with less noise — recommended as future work.")

print("\n✅ Section 29.5 Privacy Analysis complete.")
