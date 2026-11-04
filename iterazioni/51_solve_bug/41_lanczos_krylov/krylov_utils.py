"""41: utility condivise per la ricerca dei candidati con Lanczos /
Golub-Kahan (sottospazio di Krylov) in alternativa alla power iteration a
blocco di 38.

Caso simmetrico (kernel grado 2): M = X^T diag(w) X, matvec implicito
M z = X^T (w * (X z)), mai M costruita. Lanczos con piena
ri-ortogonalizzazione, m passi = m matvec; si prendono i top-r autovettori
di Ritz per |theta| (M e' simmetrica ma indefinita perche' w = y*dual ha
segno variabile, come in 38).

Caso bipartito (grado >= 3): G = X_base^T diag(w) Y_surv (n x B), mai G
costruita. Bidiagonalizzazione di Golub-Kahan-Lanczos con piena
ri-ortogonalizzazione, m passi = 2m prodotti (G v e G^T u); si prendono le
top-r terne singolari di Ritz dalla bidiagonale m x m.

Confronto a parita' di budget: PI a blocco con `steps` passi e rango r usa
r*steps matvec (grado 2) o 2*r*steps prodotti (bipartito); Lanczos con
m = r*steps passi usa lo stesso numero. Le varianti sono nominate
"pi_r{r}_s{steps}" e "lz_r{r}_m{m}"."""

import time

import numpy as np

EPS = 1e-10


def parse_variant(variant):
    """'bare' -> {'method': 'bare'}; 'pi_r3_s5' -> method pi, r 3, steps 5;
    'lz_r3_m15' -> method lz, r 3, m 15."""
    if variant == "bare":
        return {"method": "bare"}
    parts = variant.split("_")
    method = parts[0]
    r = int(parts[1][1:])
    if method == "pi":
        return {"method": "pi", "r": r, "steps": int(parts[2][1:])}
    if method == "lz":
        return {"method": "lz", "r": r, "m": int(parts[2][1:])}
    raise ValueError(variant)


def top_k_union(vectors, k_short):
    union = set()
    for col in range(vectors.shape[1]):
        union |= set(np.argsort(-np.abs(vectors[:, col]))[:k_short].tolist())
    return union


# ---------------------------------------------------------------------------
# Caso simmetrico
# ---------------------------------------------------------------------------

def block_power_square(X_train, w, n_base, r, steps, seed=25):
    """Power iteration a blocco (identica a 38). Ritorna Z (n x r), n. matvec."""
    rng = np.random.default_rng(seed)
    r_eff = min(r, n_base)
    Z = rng.normal(size=(n_base, r_eff))
    Z, _ = np.linalg.qr(Z)
    n_matvec = 0
    for _ in range(steps):
        XZ = X_train @ Z
        MZ = X_train.T @ (w[:, None] * XZ)
        n_matvec += Z.shape[1]
        if np.linalg.norm(MZ) < 1e-12:
            break
        Z, _ = np.linalg.qr(MZ)
    return Z, n_matvec


def lanczos_square(X_train, w, n_base, r, m, seed=25):
    """Lanczos con piena ri-ortogonalizzazione. Ritorna i top-r autovettori
    di Ritz per |theta| (n x r'), i valori di Ritz corrispondenti, n. matvec
    e la dimensione effettiva del sottospazio di Krylov."""
    rng = np.random.default_rng(seed)
    m_eff = min(m, n_base)
    Q = np.zeros((n_base, m_eff + 1))
    alpha = np.zeros(m_eff)
    beta = np.zeros(m_eff)
    q = rng.normal(size=n_base)
    Q[:, 0] = q / np.linalg.norm(q)

    n_matvec = 0
    steps_done = 0
    for j in range(m_eff):
        v = X_train.T @ (w * (X_train @ Q[:, j]))
        n_matvec += 1
        alpha[j] = Q[:, j] @ v
        v = v - alpha[j] * Q[:, j]
        if j > 0:
            v = v - beta[j - 1] * Q[:, j - 1]
        # piena ri-ortogonalizzazione (due passate, "twice is enough")
        for _ in range(2):
            v = v - Q[:, : j + 1] @ (Q[:, : j + 1].T @ v)
        steps_done = j + 1
        b = np.linalg.norm(v)
        beta[j] = b
        if b < EPS or j == m_eff - 1:
            break
        Q[:, j + 1] = v / b

    T = np.diag(alpha[:steps_done])
    if steps_done > 1:
        off = beta[: steps_done - 1]
        T = T + np.diag(off, 1) + np.diag(off, -1)
    theta, S = np.linalg.eigh(T)
    order = np.argsort(-np.abs(theta))[: min(r, steps_done)]
    ritz_vectors = Q[:, :steps_done] @ S[:, order]
    return ritz_vectors, theta[order], n_matvec, steps_done


def exact_square(X_train, w, r):
    """Riferimento esatto (solo diagnostica): top-r autovettori di M per |lambda|."""
    M = X_train.T @ (w[:, None] * X_train)
    lam, V = np.linalg.eigh(M)
    order = np.argsort(-np.abs(lam))[:r]
    return V[:, order], lam[order]


def sin_max_angle(A, B):
    """Massimo seno degli angoli principali tra i sottospazi generati da A e B
    (0 = coincidono, 1 = ortogonali). A, B con colonne ortonormali."""
    if A.shape[1] == 0 or B.shape[1] == 0:
        return 1.0
    sv = np.linalg.svd(A.T @ B, compute_uv=False)
    smin = float(np.clip(sv.min(), 0.0, 1.0))
    return float(np.sqrt(max(0.0, 1.0 - smin * smin)))


def orthonormalize(A):
    Q, _ = np.linalg.qr(A)
    return Q


def search_square(X_train, w, n_base, cfg, k_short, seed=25, diagnostics=True):
    """Ricerca dello shortlist per grado 2. Ritorna (union, info)."""
    r = cfg["r"]
    start = time.time()
    if cfg["method"] == "pi":
        Z, n_matvec = block_power_square(X_train, w, n_base, r, cfg["steps"], seed)
        krylov_dim = None
    else:
        Z, _, n_matvec, krylov_dim = lanczos_square(X_train, w, n_base, r, cfg["m"], seed)
    union = top_k_union(Z, k_short)
    info = {"search_time": time.time() - start, "n_matvec": n_matvec, "krylov_dim": krylov_dim}

    if diagnostics:
        V_ex, lam_ex = exact_square(X_train, w, min(r, n_base))
        union_ex = top_k_union(V_ex, k_short)
        info["hit_rate"] = len(union & union_ex) / max(1, len(union_ex))
        info["sin_max"] = sin_max_angle(orthonormalize(Z), V_ex)
        Zq = orthonormalize(Z)
        theta = np.linalg.eigvalsh(Zq.T @ (X_train.T @ (w[:, None] * (X_train @ Zq))))
        rel = abs(theta[np.argsort(-np.abs(theta))][0] - lam_ex[0]) / max(abs(lam_ex[0]), 1e-12)
        info["top1_rel_err"] = float(rel)
        info["union_size"] = len(union)
        info["union_exact_size"] = len(union_ex)
    return union, info


# ---------------------------------------------------------------------------
# Caso bipartito
# ---------------------------------------------------------------------------

def block_orthogonal_bipartite(X_base_train, Y_surv_train, w, r, steps, seed=25):
    """Block orthogonal iteration (identica a 38). Ritorna U, V, n. prodotti."""
    n, B = X_base_train.shape[1], Y_surv_train.shape[1]
    rng = np.random.default_rng(seed)
    r_eff = min(r, n, B)
    V = rng.normal(size=(B, r_eff))
    V, _ = np.linalg.qr(V)
    U = None
    n_prod = 0
    for _ in range(steps):
        YV = Y_surv_train @ V
        Un = X_base_train.T @ (w[:, None] * YV)
        n_prod += V.shape[1]
        if np.linalg.norm(Un) < 1e-12:
            break
        U, _ = np.linalg.qr(Un)

        XU = X_base_train @ U
        Vn = Y_surv_train.T @ (w[:, None] * XU)
        n_prod += U.shape[1]
        if np.linalg.norm(Vn) < 1e-12:
            break
        V, _ = np.linalg.qr(Vn)
    return U, V, n_prod


def golub_kahan_bipartite(X_base_train, Y_surv_train, w, r, m, seed=25):
    """Bidiagonalizzazione di Golub-Kahan-Lanczos con piena
    ri-ordogonalizzazione di G = X^T diag(w) Y. m passi = 2m prodotti.
    Ritorna U (n x r'), V (B x r'), valori singolari di Ritz, n. prodotti,
    dimensione effettiva."""
    n, B = X_base_train.shape[1], Y_surv_train.shape[1]
    m_eff = min(m, n, B)
    rng = np.random.default_rng(seed)

    def G_times(v):  # G v   (n)
        return X_base_train.T @ (w * (Y_surv_train @ v))

    def Gt_times(u):  # G^T u (B)
        return Y_surv_train.T @ (w * (X_base_train @ u))

    Vm = np.zeros((B, m_eff))
    Um = np.zeros((n, m_eff))
    alpha = np.zeros(m_eff)
    beta = np.zeros(m_eff)

    v = rng.normal(size=B)
    v /= np.linalg.norm(v)
    Vm[:, 0] = v
    n_prod = 0
    steps_done = 0

    u = G_times(Vm[:, 0])
    n_prod += 1
    for j in range(m_eff):
        for _ in range(2):
            if j > 0:
                u = u - Um[:, :j] @ (Um[:, :j].T @ u)
        a = np.linalg.norm(u)
        alpha[j] = a
        if a < EPS:
            break
        Um[:, j] = u / a
        steps_done = j + 1
        if j == m_eff - 1:
            break
        vv = Gt_times(Um[:, j])
        n_prod += 1
        vv = vv - a * Vm[:, j]
        for _ in range(2):
            vv = vv - Vm[:, : j + 1] @ (Vm[:, : j + 1].T @ vv)
        b = np.linalg.norm(vv)
        beta[j] = b
        if b < EPS:
            break
        Vm[:, j + 1] = vv / b
        u = G_times(Vm[:, j + 1]) - b * Um[:, j]
        n_prod += 1

    if steps_done == 0:
        return None, np.zeros((B, 0)), np.zeros(0), n_prod, 0
    Bd = np.diag(alpha[:steps_done])
    if steps_done > 1:
        Bd = Bd + np.diag(beta[: steps_done - 1], 1)
    P, S, Qt = np.linalg.svd(Bd)
    k = min(r, steps_done)
    U = Um[:, :steps_done] @ P[:, :k]
    V = Vm[:, :steps_done] @ Qt.T[:, :k]
    return U, V, S[:k], n_prod, steps_done


def exact_bipartite(X_base_train, Y_surv_train, w, r):
    G = X_base_train.T @ (w[:, None] * Y_surv_train)
    Uf, S, Vt = np.linalg.svd(G, full_matrices=False)
    k = min(r, len(S))
    return Uf[:, :k], Vt.T[:, :k], S[:k]


def search_bipartite(X_base_train, Y_surv_train, w, cfg, k1_short, k2_short, seed=25, diagnostics=True):
    """Ricerca dello shortlist bipartita (grado >= 3). Ritorna
    (base_union, surv_union, info)."""
    r = cfg["r"]
    n, B = X_base_train.shape[1], Y_surv_train.shape[1]
    start = time.time()
    if cfg["method"] == "pi":
        U, V, n_prod = block_orthogonal_bipartite(X_base_train, Y_surv_train, w, r, cfg["steps"], seed)
        krylov_dim = None
    else:
        U, V, _, n_prod, krylov_dim = golub_kahan_bipartite(X_base_train, Y_surv_train, w, r, cfg["m"], seed)
    base_union = top_k_union(U, k1_short) if U is not None else set()
    surv_union = top_k_union(V, k2_short)
    info = {"search_time": time.time() - start, "n_matvec": n_prod, "krylov_dim": krylov_dim}

    if diagnostics and U is not None and n * B <= 4_000_000:
        U_ex, V_ex, S_ex = exact_bipartite(X_base_train, Y_surv_train, w, min(r, n, B))
        b_ex = top_k_union(U_ex, k1_short)
        s_ex = top_k_union(V_ex, k2_short)
        info["hit_rate_base"] = len(base_union & b_ex) / max(1, len(b_ex))
        info["hit_rate_surv"] = len(surv_union & s_ex) / max(1, len(s_ex))
        info["sin_max_U"] = sin_max_angle(orthonormalize(U), U_ex)
        info["sin_max_V"] = sin_max_angle(orthonormalize(V), V_ex)
        Uq, Vq = orthonormalize(U), orthonormalize(V)
        sv_est = np.linalg.svd(Uq.T @ (X_base_train.T @ (w[:, None] * (Y_surv_train @ Vq))), compute_uv=False)
        info["top1_rel_err"] = float(abs(sv_est.max() - S_ex[0]) / max(abs(S_ex[0]), 1e-12))
    return base_union, surv_union, info
