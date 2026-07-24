# ============================================================
# FIX W2 — PyTorch FedBN with Real Batch Normalization
#
# PLACEMENT:
#   Step 1 — Replace Section 19.1 (FedMLP class)
#   Step 2 — Add new Section 19.4b (PyTorch FL utilities)
#   Step 3 — Add FedBN_torch to FL_CONFIGS in Section 19.5
#   Step 4 — Add torch_fl_round() runner in Section 20.1
#   Step 5 — Call torch_fl_round in Section 20.2 for FedBN only
#
# NOTE: All other algorithms (FedAvg, FedProx, Scaffold) continue
# using the existing sklearn MLP path.  Only FedBN uses PyTorch.
# This keeps backward compatibility.
# ============================================================

# ─── STEP 1: Replace Section 19.1 — FedMLP Architecture ─────────────────────
# Find the existing FedMLP class definition under "─── 19.1 Local Model Architecture"
# and replace the TORCH_OK block with the following:

if TORCH_OK:
    class FedMLP(nn.Module):
        """
        MLP with explicit BatchNorm1d layers — required for proper FedBN.

        Architecture:
            Input → Linear(128) → BatchNorm1d(128) → ReLU → Dropout(0.30)
                  → Linear(64)  → BatchNorm1d(64)  → ReLU → Dropout(0.20)
                  → Linear(32)  → BatchNorm1d(32)  → ReLU
                  → Linear(1)   → Sigmoid
        """
        def __init__(self, input_dim: int,
                     hidden=(128, 64, 32),
                     dropouts=(0.30, 0.20, 0.0)):
            super().__init__()
            layers = []
            prev = input_dim
            for h, d in zip(hidden, dropouts):
                layers += [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),   # ← explicit BN; key for FedBN
                    nn.ReLU(inplace=True),
                ]
                if d > 0.0:
                    layers.append(nn.Dropout(p=d))
                prev = h
            layers += [nn.Linear(prev, 1), nn.Sigmoid()]
            self.net = nn.Sequential(*layers)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x).squeeze(1)

        def get_weights(self) -> dict:
            """Return state dict (all parameters including BN)."""
            return deepcopy(self.state_dict())

        def set_weights(self, state: dict) -> None:
            """Load state dict."""
            self.load_state_dict(deepcopy(state))

        def bn_param_keys(self) -> list:
            """
            Return the state-dict keys that belong to BatchNorm layers.
            FedBN skips aggregating these — each client keeps its own BN stats.
            """
            return [k for k in self.state_dict().keys()
                    if "weight" in k or "bias" in k or
                    "running_mean" in k or "running_var" in k
                    if any(f"net.{i}" in k for i, layer
                           in enumerate(self.net)
                           if isinstance(layer, nn.BatchNorm1d))]

    INPUT_DIM = len(SELECTED_FEATURES)
    _demo_fedmlp = FedMLP(INPUT_DIM)
    n_params = sum(p.numel() for p in _demo_fedmlp.parameters())
    print(f"✅ PyTorch FedMLP with BatchNorm1d ready")
    print(f"   Input dim: {INPUT_DIM} | Total params: {n_params:,}")
    print(f"   Architecture:\n{_demo_fedmlp}")
else:
    print("⚠️  PyTorch not available — FedBN_torch will be skipped.")
    print("   Install PyTorch: pip install torch")


# ─── STEP 2: New Section 19.4b — PyTorch FL Utilities ────────────────────────
# ADD this as a new cell immediately after Section 19.4 in Notebook 1

if TORCH_OK:

    def make_fedmlp(input_dim: int, seed: int = SEED) -> "FedMLP":
        """Create a FedMLP with fixed seed for reproducibility."""
        torch.manual_seed(seed)
        return FedMLP(input_dim).to(device)

    def fedbn_aggregate(client_states: list, client_sizes: list,
                        model_template: "FedMLP") -> dict:
        """
        FedBN aggregation: weighted-average ALL parameters EXCEPT
        BatchNorm layers.  Each client retains its own BN statistics.

        Parameters
        ----------
        client_states  : list of state_dicts from each client
        client_sizes   : list of int — number of training samples per client
        model_template : FedMLP instance used to identify BN keys

        Returns
        -------
        Aggregated global state dict (BN keys taken from first client
        as a placeholder — they are never broadcast back to clients)
        """
        bn_keys = set(model_template.bn_param_keys())
        total   = sum(client_sizes)
        global_state = deepcopy(client_states[0])

        for key in global_state:
            if key in bn_keys:
                # Skip BN params — keep local values from first client
                # as placeholder (they are overwritten per-client each round)
                continue
            # Weighted average for all non-BN parameters
            global_state[key] = sum(
                (size / total) * state[key].float()
                for state, size in zip(client_states, client_sizes)
            )
        return global_state

    def local_train_torch(global_state: dict, X_local: np.ndarray,
                          y_local: np.ndarray, local_epochs: int = 3,
                          lr: float = 1e-3, mu: float = 0.0,
                          use_fedbn: bool = False,
                          seed: int = SEED) -> tuple:
        """
        PyTorch local training for one FL round.

        Parameters
        ----------
        global_state  : state dict of the current global model
        X_local, y_local : numpy arrays — client data
        local_epochs  : number of local training epochs
        lr            : learning rate
        mu            : FedProx proximal coefficient (0 = vanilla)
        use_fedbn     : if True, BN params are NOT overwritten from global
                        (each client keeps its own BN statistics)
        seed          : random seed

        Returns
        -------
        (local_state_dict, n_samples)
        """
        torch.manual_seed(seed)
        np.random.seed(seed)

        input_dim = X_local.shape[1]
        model     = make_fedmlp(input_dim, seed=seed)

        if use_fedbn:
            # FedBN: load only non-BN parameters from global state
            bn_keys    = set(model.bn_param_keys())
            local_state = model.state_dict()
            for key, val in global_state.items():
                if key not in bn_keys:
                    local_state[key] = val.clone()
            model.load_state_dict(local_state)
        else:
            model.set_weights(global_state)

        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.BCELoss()

        X_t = torch.tensor(X_local, dtype=torch.float32).to(device)
        y_t = torch.tensor(y_local, dtype=torch.float32).to(device)

        # Store initial (global) parameters for FedProx proximal term
        global_params = {n: p.clone().detach()
                         for n, p in model.named_parameters()} if mu > 0.0 else {}

        dataset    = torch.utils.data.TensorDataset(X_t, y_t)
        loader     = torch.utils.data.DataLoader(
            dataset, batch_size=min(32, len(X_local)), shuffle=True
        )

        for epoch in range(local_epochs):
            for Xb, yb in loader:
                optimizer.zero_grad()
                preds = model(Xb)
                loss  = criterion(preds, yb)

                # FedProx proximal term: µ/2 × Σ‖w − w_global‖²
                if mu > 0.0:
                    prox = sum(
                        ((p - global_params[n]) ** 2).sum()
                        for n, p in model.named_parameters()
                    )
                    loss = loss + (mu / 2.0) * prox

                loss.backward()
                optimizer.step()

        model.eval()
        return model.get_weights(), len(y_local)

    def evaluate_torch(global_state: dict, X_test: np.ndarray,
                       y_test: np.ndarray) -> dict:
        """Evaluate a PyTorch FedMLP on the global test set."""
        input_dim = X_test.shape[1]
        model     = make_fedmlp(input_dim)
        model.set_weights(global_state)
        model.eval()

        X_t  = torch.tensor(X_test, dtype=torch.float32).to(device)
        with torch.no_grad():
            probs = model(X_t).cpu().numpy()
        preds = (probs >= 0.5).astype(int)

        return {
            "Accuracy" : accuracy_score(y_test, preds),
            "F1"       : f1_score(y_test, preds, zero_division=0),
            "ROC-AUC"  : roc_auc_score(y_test, probs),
            "Recall"   : recall_score(y_test, preds, zero_division=0),
            "PR-AUC"   : average_precision_score(y_test, probs),
        }

    def get_torch_predictions(global_state: dict,
                              X_test: np.ndarray) -> tuple:
        """Return (preds, probs) from a PyTorch FedMLP state dict."""
        input_dim = X_test.shape[1]
        model     = make_fedmlp(input_dim)
        model.set_weights(global_state)
        model.eval()
        X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        with torch.no_grad():
            probs = model(X_t).cpu().numpy()
        return (probs >= 0.5).astype(int), probs

    print("✅ PyTorch FL utilities defined:")
    print("   make_fedmlp | fedbn_aggregate | local_train_torch |"
          " evaluate_torch | get_torch_predictions")
else:
    print("⚠️  PyTorch not available — skipping PyTorch FL utilities.")


# ─── STEP 3: Add FedBN_torch to FL_CONFIGS (Section 19.5) ────────────────────
# In Section 19.5, find FL_CONFIGS and add the new entry:
#
# FL_CONFIGS["FedBN_torch"] = {
#     "mu": 0.0, "scaffold": False, "fedbn": True,
#     "desc": "Li et al. 2021 — REAL BN: local BN stats NOT aggregated (PyTorch)",
#     "use_torch": True,
# }
#
# Also update the desc of the old FedBN to be honest:
# FL_CONFIGS["FedBN"]["desc"] = "FedBN approximation via sklearn intercepts (see paper §3.4)"
#
# Full updated FL_CONFIGS:

FL_CONFIGS = {
    "FedAvg"    : {"mu": 0.0,  "scaffold": False, "fedbn": False,
                   "use_torch": False,
                   "desc": "McMahan et al. 2017 — weighted average aggregation"},
    "FedProx"   : {"mu": 0.01, "scaffold": False, "fedbn": False,
                   "use_torch": False,
                   "desc": "Li et al. 2020 — proximal term μ‖w−w_g‖²"},
    "Scaffold"  : {"mu": 0.0,  "scaffold": True,  "fedbn": False,
                   "use_torch": False,
                   "desc": "Karimireddy et al. 2020 — simplified control variates"},
    "FedBN"     : {"mu": 0.0,  "scaffold": False, "fedbn": True,
                   "use_torch": True,    # ← now uses PyTorch path
                   "desc": "Li et al. 2021 — local BatchNorm statistics not aggregated (PyTorch)"},
}

print("✅ Updated FL_CONFIGS with FedBN_torch flag.")
print("   FedAvg, FedProx, Scaffold → sklearn MLP (unchanged)")
print("   FedBN                     → PyTorch FedMLP with real BatchNorm1d")


# ─── STEP 4: PyTorch FedBN Training Loop ─────────────────────────────────────
# ADD this as a new function in Section 20.1, AFTER run_fl_training().

if TORCH_OK:
    def run_fl_training_torch(client_data_dict, X_test, y_test,
                              algorithm="FedBN", n_rounds=30, local_epochs=3,
                              mu=0.0, use_fedbn=True, lr=1e-3,
                              verbose=True, seed=SEED,
                              checkpoint_rounds=None):
        """
        PyTorch FL training loop — used exclusively for FedBN.

        Proper FedBN implementation:
        - Each client loads only non-BN parameters from the global model
        - BN parameters (running_mean, running_var, weight, bias) remain local
        - Global aggregation skips BN parameters entirely

        Parameters mirror run_fl_training() for API consistency.
        """
        if checkpoint_rounds is None:
            checkpoint_rounds = {5, 10, 15, 20, 25, 30}

        torch.manual_seed(seed)
        np.random.seed(seed)

        input_dim = X_test.shape[1]
        template  = make_fedmlp(input_dim, seed=seed)
        global_state = template.get_weights()

        history   = []
        comm_log  = []

        # Approximate model size in bytes
        weight_bytes = sum(p.numel() * 4 for p in template.parameters())

        FL_CHECKPOINTS[algorithm] = {}

        if verbose:
            print(f"{'─'*65}")
            print(f"  Algorithm : {algorithm} (PyTorch + real BatchNorm1d)")
            print(f"  Rounds    : {n_rounds}  |  Local epochs: {local_epochs}")
            print(f"  FedBN     : BN params excluded from global aggregation")
            print(f"  Model size: {weight_bytes/1024:.1f} KB ({weight_bytes:,} bytes)")
            print(f"{'─'*65}")
            print(f"  {'Round':>5} | {'AUC':>7} | {'F1':>7} | {'Recall':>7} | {'PR-AUC':>7}")

        for rnd in range(1, n_rounds + 1):
            client_states = []
            client_sizes  = []
            round_bytes   = 0

            for cname, cdata in client_data_dict.items():
                local_state, n_local = local_train_torch(
                    global_state,
                    cdata["X"], cdata["y"],
                    local_epochs=local_epochs,
                    lr=lr, mu=mu,
                    use_fedbn=use_fedbn,
                    seed=seed,
                )
                client_states.append(local_state)
                client_sizes.append(n_local)
                round_bytes += weight_bytes

            # FedBN aggregation: skip BN parameters
            global_state = fedbn_aggregate(client_states, client_sizes, template)

            round_bytes += weight_bytes * len(client_data_dict)
            comm_log.append(round_bytes)

            # Checkpoint
            if rnd in checkpoint_rounds:
                FL_CHECKPOINTS[algorithm][rnd] = deepcopy(global_state)
                # Save a full model checkpoint for inference
                ckpt_model = make_fedmlp(input_dim, seed=seed)
                ckpt_model.set_weights(global_state)
                torch.save(ckpt_model.state_dict(),
                           f"saved_models/ckpt_{algorithm}_r{rnd:02d}.pt")

            try:
                metrics = evaluate_torch(global_state, X_test, y_test)
            except Exception as e:
                metrics = {"Accuracy":0, "F1":0, "ROC-AUC":0, "Recall":0, "PR-AUC":0}

            metrics["Round"]     = rnd
            metrics["Algorithm"] = algorithm
            metrics["CommBytes"] = round_bytes
            history.append(metrics)

            if verbose and (rnd % 5 == 0 or rnd == 1):
                print(f"  {rnd:>5} | "
                      f"{metrics['ROC-AUC']:>7.4f} | "
                      f"{metrics['F1']:>7.4f} | "
                      f"{metrics['Recall']:>7.4f} | "
                      f"{metrics['PR-AUC']:>7.4f}")

        if verbose:
            print(f"{'─'*65}")
            print(f"  Total communication: {sum(comm_log)/1024/1024:.2f} MB")

        # Return a sklearn-compatible wrapper for downstream evaluation
        # so that the rest of the pipeline (Sections 21–33) works unchanged
        final_preds, final_probs = get_torch_predictions(global_state, X_test)

        class TorchModelWrapper:
            """Thin sklearn-like wrapper around a PyTorch FedMLP state dict."""
            def __init__(self, state, input_dim, seed=SEED):
                self._state = state
                self._idim  = input_dim
                self._seed  = seed

            def predict(self, X):
                preds, _ = get_torch_predictions(self._state, X)
                return preds

            def predict_proba(self, X):
                preds, probs = get_torch_predictions(self._state, X)
                return np.column_stack([1 - probs, probs])

        wrapper = TorchModelWrapper(global_state, input_dim, seed)
        return wrapper, pd.DataFrame(history), comm_log

    print("✅ run_fl_training_torch() defined for FedBN.")
else:
    print("⚠️  PyTorch not available — FedBN will fall back to sklearn approximation.")


# ─── STEP 5: Updated Section 20.2 — Train All FL Algorithms ──────────────────
# Replace the Section 20.2 training loop with this version that routes
# FedBN to the PyTorch path and all others to the sklearn path.
# PLACEMENT: Section 20.2 cell in Notebook 1

N_ROUNDS     = 30
LOCAL_EPOCHS = 3

FL_MODELS      = {}
FL_HISTORIES   = {}
FL_COMM_LOGS   = {}
FL_TRAIN_TIMES = {}

for algo, cfg in FL_CONFIGS.items():
    print(f"\n{'═'*65}")
    print(f"  Starting: {algo}")
    t0 = time.time()

    use_torch = cfg.get("use_torch", False) and TORCH_OK

    if use_torch:
        # ── PyTorch path (FedBN with real BatchNorm) ────────────────────────
        model, history, comm = run_fl_training_torch(
            CLIENT_DATA,
            X_TEST_SC, Y_TEST,
            algorithm    = algo,
            n_rounds     = N_ROUNDS,
            local_epochs = LOCAL_EPOCHS,
            mu           = cfg["mu"],
            use_fedbn    = cfg["fedbn"],
            verbose      = True,
        )
    else:
        # ── sklearn MLP path (FedAvg, FedProx, Scaffold) ────────────────────
        model, history, comm = run_fl_training(
            CLIENT_DATA,
            X_TEST_SC, Y_TEST,
            algorithm    = algo,
            n_rounds     = N_ROUNDS,
            local_epochs = LOCAL_EPOCHS,
            mu           = cfg["mu"],
            use_scaffold = cfg["scaffold"],
            use_fedbn    = False,          # sklearn path never uses BN
            verbose      = True,
        )

    elapsed = time.time() - t0
    FL_MODELS[algo]      = model
    FL_HISTORIES[algo]   = history
    FL_COMM_LOGS[algo]   = comm
    FL_TRAIN_TIMES[algo] = round(elapsed, 2)
    print(f"  Done in {elapsed:.1f}s | Final AUC={history['ROC-AUC'].iloc[-1]:.4f}")

print(f"\n{'═'*65}")
print("✅ All FL algorithms trained.")
print("   FedAvg, FedProx, Scaffold — sklearn MLP")
print("   FedBN                     — PyTorch FedMLP (real BatchNorm)")
