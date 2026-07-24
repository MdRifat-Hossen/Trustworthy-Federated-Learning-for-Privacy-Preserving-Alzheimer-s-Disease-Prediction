# ============================================================
# FIX W4 — Corrected local_train function
# PLACEMENT: Replace the entire local_train() function in
#   - Notebook 1, Section 19.4 (cell "─── 19.4 FL Algorithm Implementations")
#   - Notebook 2, Section 21.0 Bootstrap (the short local_train definition)
# Both definitions must be replaced.
# ============================================================

def local_train(global_weights, X_local, y_local,
                local_epochs=3, mu=0.0, control_variate=None, seed=SEED):
    """
    Train a local MLP for one FL round — FIXED version.

    Key fix: Architecture is initialised via a minimal 1-iteration warm-up
    on a tiny dummy dataset, then global weights are injected BEFORE any
    real training begins.  The old version called fit() twice, wasting one
    full training pass on random weights before injecting global weights.

    Parameters
    ----------
    global_weights   : list of np.ndarray — current global model weights
    X_local, y_local : local client data
    local_epochs     : number of local training epochs
    mu               : FedProx proximal coefficient (0 = vanilla FedAvg)
    control_variate  : Scaffold correction term (None = no correction)
    seed             : random seed

    Returns
    -------
    (local_model, local_weights)
    """
    # ── Step 1: Minimal warm-up to initialise architecture ──────────────────
    # We need at least one sample per class to create all weight matrices.
    # We use 4 synthetic samples — just enough to trigger sklearn's
    # internal architecture initialisation.  max_iter=1 means only the
    # weight-matrix shapes are created; no meaningful learning happens.
    input_dim = X_local.shape[1]
    np.random.seed(seed)
    X_dummy = np.vstack([
        X_local[y_local == 0][:2] if (y_local == 0).sum() >= 2
        else np.random.randn(2, input_dim),
        X_local[y_local == 1][:2] if (y_local == 1).sum() >= 2
        else np.random.randn(2, input_dim),
    ])
    y_dummy = np.array([0, 0, 1, 1])

    local_model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=min(32, len(X_local)),
        max_iter=1,            # ← architecture init only; no learning
        warm_start=True,
        random_state=seed,
        early_stopping=False,
    )
    local_model.fit(X_dummy, y_dummy)   # creates coefs_ and intercepts_

    # ── Step 2: Inject global weights BEFORE real training ──────────────────
    local_model = set_sklearn_weights(local_model, global_weights)

    # ── Step 3: Real local training from the global starting point ──────────
    local_model.set_params(max_iter=local_epochs, warm_start=True)
    local_model.fit(X_local, y_local)   # trains from global weights — correct

    local_weights = get_sklearn_weights(local_model)

    # ── Step 4: FedProx proximal pull toward global weights ──────────────────
    # Shrinks local update by µ × (local_w − global_w)
    if mu > 0.0:
        local_weights = [
            lw - mu * (lw - gw)
            for lw, gw in zip(local_weights, global_weights)
        ]
        local_model = set_sklearn_weights(local_model, local_weights)

    # ── Step 5: Scaffold control-variate correction ──────────────────────────
    # Subtracts the per-client drift correction term
    if control_variate is not None:
        local_weights = [
            lw - cv
            for lw, cv in zip(local_weights, control_variate)
        ]
        local_model = set_sklearn_weights(local_model, local_weights)

    return local_model, local_weights


# ── Compact bootstrap version for Notebook 2 Section 21.0 ───────────────────
# Replace the one-liner local_train in the bootstrap cell with this:

def local_train(gw, X, y, epochs=3, mu=0.0, cv=None, seed=SEED):
    """Corrected bootstrap local_train — inits architecture before injecting weights."""
    input_dim = X.shape[1]
    np.random.seed(seed)
    X_d = np.vstack([
        X[y==0][:2] if (y==0).sum()>=2 else np.random.randn(2, input_dim),
        X[y==1][:2] if (y==1).sum()>=2 else np.random.randn(2, input_dim),
    ])
    y_d = np.array([0,0,1,1])
    m = MLPClassifier(hidden_layer_sizes=(128,64,32), max_iter=1,
                      warm_start=True, random_state=seed)
    m.fit(X_d, y_d)           # architecture init only
    m = set_w(m, gw)          # inject global weights BEFORE training
    m.set_params(max_iter=epochs, warm_start=True)
    m.fit(X, y)               # train from global weights
    lw = get_w(m)
    if mu > 0:  lw = [l - mu*(l-g) for l,g in zip(lw,gw)]
    if cv is not None: lw = [l - c for l,c in zip(lw,cv)]
    return m, lw
