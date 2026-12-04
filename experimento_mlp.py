"""
Perceptron multicamadas passo a passo: da entrada à retropropagação.
Código complementar do artigo (Tema 26).

Executa todos os experimentos do artigo e grava:
  - resultados.json  : todos os valores numéricos citados no texto e nas tabelas
  - figuras/*.pdf    : figuras em tons de cinza usadas no artigo

Uso:  python experimento_mlp.py
Requisitos: numpy 2.3.5, scikit-learn 1.8.0, matplotlib (versões usadas no artigo).
"""
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.neural_network import MLPClassifier

AQUI = Path(__file__).resolve().parent
FIG = AQUI / "figuras"
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Base de dados: tabela-verdade do XOR (4 exemplos, 2 atributos)
# ---------------------------------------------------------------------------
X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([[0.0], [1.0], [1.0], [0.0]])
N_EX = X.shape[0]

EPOCAS = 2000
LR = 0.5
SEMENTES_COMPARACAO = list(range(30))  # NumPy x scikit-learn
SEMENTES_SENSIBILIDADE = list(range(30))  # varredura da taxa de aprendizagem
TAXAS = [0.1, 0.5, 1.0, 2.0]
EPOCAS_LONGAS = 20000  # diagnóstico das execuções que não convergiram


def sigmoide(z):
    return 1.0 / (1.0 + np.exp(-z))


def forward(X, W, b, V, c):
    """Propagação direta: devolve ativações ocultas H e previsões P."""
    H = sigmoide(X @ W + b)
    P = sigmoide(H @ V + c)
    return H, P


def perda(P, Y=y):
    """Entropia cruzada binária média."""
    P = np.clip(P, 1e-15, 1 - 1e-15)
    return float(-np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P)))


def gradientes(X, Y, W, b, V, c):
    """Retropropagação para o lote completo."""
    H, P = forward(X, W, b, V, c)
    E = P - Y
    Q = (E @ V.T) * H * (1 - H)
    n = X.shape[0]
    return {
        "W": X.T @ Q / n,
        "b": Q.mean(0),
        "V": H.T @ E / n,
        "c": E.mean(0),
    }, H, P, E, Q


def passo(W, b, V, c, lr):
    g, *_ = gradientes(X, y, W, b, V, c)
    W -= lr * g["W"]
    b -= lr * g["b"]
    V -= lr * g["V"]
    c -= lr * g["c"]
    return g


def inicializa(seed):
    """Glorot uniforme com fator 6, aplicado a pesos e vieses de cada camada."""
    rng = np.random.RandomState(seed)
    lim1 = np.sqrt(6 / (2 + 2))
    lim2 = np.sqrt(6 / (2 + 1))
    W = rng.uniform(-lim1, lim1, (2, 2))
    b = rng.uniform(-lim1, lim1, 2)
    V = rng.uniform(-lim2, lim2, (2, 1))
    c = rng.uniform(-lim2, lim2, 1)
    return W, b, V, c


def norma_grad(g):
    return float(np.sqrt(sum(np.sum(v**2) for v in g.values())))


R = {}  # todos os resultados reportados

# ---------------------------------------------------------------------------
# Ambiente
# ---------------------------------------------------------------------------
R["ambiente"] = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "sklearn": sklearn.__version__,
    "matplotlib": matplotlib.__version__,
    "sistema": platform.platform(),
    "processador": platform.processor() or platform.machine(),
}

# ---------------------------------------------------------------------------
# Experimento 1: época manual com pesos fixos
# ---------------------------------------------------------------------------
W0 = np.array([[0.1, 0.2], [0.3, 0.4]])
b0 = np.zeros(2)
V0 = np.array([[0.5], [-0.4]])
c0 = np.zeros(1)
g0, H0, P0, E0, Q0 = gradientes(X, y, W0, b0, V0, c0)
L0 = perda(P0)
W1, b1, V1, c1 = W0 - LR * g0["W"], b0 - LR * g0["b"], V0 - LR * g0["V"], c0 - LR * g0["c"]
L1 = perda(forward(X, W1, b1, V1, c1)[1])
R["manual"] = {
    "Z": (X @ W0 + b0).tolist(),
    "H": H0.tolist(),
    "U": (H0 @ V0 + c0).ravel().tolist(),
    "P": P0.ravel().tolist(),
    "E": E0.ravel().tolist(),
    "Q": Q0.tolist(),
    "grad": {k: np.asarray(v).ravel().tolist() for k, v in g0.items()},
    "atualizado": {
        "W": W1.ravel().tolist(),
        "b": b1.tolist(),
        "V": V1.ravel().tolist(),
        "c": c1.tolist(),
    },
    "perda_inicial": L0,
    "perda_apos": L1,
    "acertos_iniciais": int(((P0 >= 0.5) == y).sum()),
}

# Verificação dos gradientes por diferenças finitas centrais
EPS = 1e-6
params = {"W": W0, "b": b0, "V": V0, "c": c0}
max_abs, max_rel = 0.0, 0.0
for nome, arr in params.items():
    for idx in np.ndindex(arr.shape):
        mais = {k: v.copy() for k, v in params.items()}
        menos = {k: v.copy() for k, v in params.items()}
        mais[nome][idx] += EPS
        menos[nome][idx] -= EPS
        num = (perda(forward(X, **mais)[1]) - perda(forward(X, **menos)[1])) / (2 * EPS)
        ana = np.asarray(g0[nome])[idx]
        max_abs = max(max_abs, abs(num - ana))
        max_rel = max(max_rel, abs(num - ana) / max(abs(num) + abs(ana), 1e-12))
R["gradcheck"] = {"eps": EPS, "max_abs": max_abs, "max_rel": max_rel}


# ---------------------------------------------------------------------------
# Experimento 2: NumPy x scikit-learn com parâmetros iniciais compartilhados
# ---------------------------------------------------------------------------
def compara(seed):
    W, b, V, c = inicializa(seed)
    m = MLPClassifier(
        hidden_layer_sizes=(2,),
        activation="logistic",
        solver="sgd",
        alpha=0.0,
        batch_size=4,
        learning_rate="constant",
        learning_rate_init=LR,
        momentum=0.0,
        nesterovs_momentum=False,
        shuffle=False,
        random_state=seed,
    )
    # chamada preparatória: cria as estruturas internas do estimador
    m.partial_fit(X, y.ravel(), classes=[0, 1])
    m.coefs_ = [W.copy(), V.copy()]
    m.intercepts_ = [b.copy(), c.copy()]
    la, lb = np.empty(EPOCAS), np.empty(EPOCAS)
    for i in range(EPOCAS):
        passo(W, b, V, c, LR)
        m.partial_fit(X, y.ravel())
        la[i] = perda(forward(X, W, b, V, c)[1])
        lb[i] = perda(m.predict_proba(X)[:, 1:2])
    pa = forward(X, W, b, V, c)[1].ravel()
    pb = m.predict_proba(X)[:, 1]
    return la, lb, pa, pb, (W, b, V, c)


t0 = time.perf_counter()
res = [compara(s) for s in SEMENTES_COMPARACAO]
tempo_comp = time.perf_counter() - t0
A = np.array([r[0] for r in res])
B = np.array([r[1] for r in res])
PA = np.array([r[2] for r in res])
PB = np.array([r[3] for r in res])
acc_a = ((PA >= 0.5) == y.ravel()).mean(1)
acc_b = ((PB >= 0.5) == y.ravel()).mean(1)
final = A[:, -1]
convergiu = acc_a == 1.0

R["comparacao"] = {
    "sementes": SEMENTES_COMPARACAO,
    "epocas": EPOCAS,
    "lr": LR,
    "tempo_s": tempo_comp,
    "perda_final": final.tolist(),
    "perda_final_sklearn": B[:, -1].tolist(),
    "acuracia": acc_a.tolist(),
    "acuracia_sklearn": acc_b.tolist(),
    "previsoes_iguais": bool(((PA >= 0.5) == (PB >= 0.5)).all()),
    "dif_max_perda": float(np.abs(A - B).max()),
    "dif_max_prob": float(np.abs(PA - PB).max()),
    "perda_media": float(final.mean()),
    "perda_dp": float(final.std()),
    "perda_mediana": float(np.median(final)),
    "acc_media": float(acc_a.mean()),
    "acc_dp": float(acc_a.std()),
    "n_convergiu": int(convergiu.sum()),
    "perda_media_convergiu": float(final[convergiu].mean()),
    "perda_dp_convergiu": float(final[convergiu].std()),
    "perda_media_nao_convergiu": float(final[~convergiu].mean()) if (~convergiu).any() else None,
    "sementes_nao_convergiu": [s for s, ok in zip(SEMENTES_COMPARACAO, convergiu) if not ok],
    "acc_nao_convergiu": acc_a[~convergiu].tolist(),
    "checkpoints": {
        str(e): {"media": float(A[:, e - 1].mean()), "dp": float(A[:, e - 1].std())}
        for e in [1, 100, 500, 1000, 1500, 2000]
    },
    "semente0_prob": PA[0].tolist(),
    "semente0_prob_sklearn": PB[0].tolist(),
    # primeiras cinco sementes, para continuidade com a versão anterior
    "cinco_primeiras": {
        "perda": final[:5].tolist(),
        "acc": acc_a[:5].tolist(),
        "media": float(final[:5].mean()),
        "dp": float(final[:5].std()),
        "acc_media": float(acc_a[:5].mean()),
        "acc_dp": float(acc_a[:5].std()),
    },
}

# ---------------------------------------------------------------------------
# Experimento 3: sensibilidade à taxa de aprendizagem (NumPy)
# ---------------------------------------------------------------------------
def treina(seed, lr, epocas, registrar=False):
    W, b, V, c = inicializa(seed)
    hist_l, hist_g = [], []
    for _ in range(epocas):
        g = passo(W, b, V, c, lr)
        if registrar:
            hist_l.append(perda(forward(X, W, b, V, c)[1]))
            hist_g.append(norma_grad(g))
    P = forward(X, W, b, V, c)[1].ravel()
    return (W, b, V, c), P, np.array(hist_l), np.array(hist_g)


sens = {}
for lr in TAXAS:
    perdas, accs, ep_limiar = [], [], []
    for s in SEMENTES_SENSIBILIDADE:
        _, P, hl, _ = treina(s, lr, EPOCAS, registrar=True)
        perdas.append(perda(P[:, None]))
        accs.append(float(((P >= 0.5) == y.ravel()).mean()))
        abaixo = np.nonzero(hl < 0.1)[0]
        ep_limiar.append(int(abaixo[0]) + 1 if abaixo.size else None)
    perdas, accs = np.array(perdas), np.array(accs)
    atingiu = [e for e in ep_limiar if e is not None]
    sens[str(lr)] = {
        "perda_media": float(perdas.mean()),
        "perda_dp": float(perdas.std()),
        "acc_media": float(accs.mean()),
        "acc_dp": float(accs.std()),
        "n_convergiu": int((accs == 1.0).sum()),
        "n_limiar": len(atingiu),
        "epoca_limiar_mediana": float(np.median(atingiu)) if atingiu else None,
    }
R["sensibilidade"] = {"sementes": len(SEMENTES_SENSIBILIDADE), "epocas": EPOCAS, "taxas": sens}

# ---------------------------------------------------------------------------
# Experimento 4: diagnóstico das sementes que não convergiram (treino longo)
# ---------------------------------------------------------------------------
diag = {}
curvas_diag = {}
for s in R["comparacao"]["sementes_nao_convergiu"]:
    (W, b, V, c), P, hl, hg = treina(s, LR, EPOCAS_LONGAS, registrar=True)
    H = forward(X, W, b, V, c)[0]
    diag[str(s)] = {
        "perda": {str(e): float(hl[e - 1]) for e in [2000, 5000, 10000, 20000]},
        "norma_grad": {str(e): float(hg[e - 1]) for e in [2000, 5000, 10000, 20000]},
        "prob_final": P.tolist(),
        "acc_final": float(((P >= 0.5) == y.ravel()).mean()),
        "H_final": H.tolist(),
        "W": W.tolist(),
        "V": V.ravel().tolist(),
    }
    curvas_diag[s] = (hl, hg)
# referência: semente 0 no mesmo horizonte
_, P0l, hl0, hg0 = treina(0, LR, EPOCAS_LONGAS, registrar=True)
diag["referencia_semente0"] = {
    "perda": {str(e): float(hl0[e - 1]) for e in [2000, 5000, 10000, 20000]},
    "norma_grad": {str(e): float(hg0[e - 1]) for e in [2000, 5000, 10000, 20000]},
}
R["diagnostico"] = {"epocas": EPOCAS_LONGAS, "sementes": diag}

# ---------------------------------------------------------------------------
# Figuras (tons de cinza)
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
    }
)
from matplotlib.ticker import FuncFormatter

virgula = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
t = np.arange(1, EPOCAS + 1)

# Figura: curvas de perda NumPy x scikit-learn
fig, ax = plt.subplots(figsize=(5.6, 2.8))
for i in range(A.shape[0]):
    ax.plot(t, A[i], color="0.82", lw=0.6, zorder=1)
ax.plot([], [], color="0.82", lw=0.8, label="execuções individuais (NumPy)")
ax.fill_between(t, A.mean(0) - A.std(0), A.mean(0) + A.std(0), color="0.55", alpha=0.25, lw=0, label="média ± 1 DP")
ax.plot(t, A.mean(0), color="black", lw=1.4, label="média NumPy")
ax.plot(t, B.mean(0), color="0.35", lw=1.4, ls=(0, (4, 3)), label="média scikit-learn")
ax.set_xlabel("Época")
ax.set_ylabel("Entropia cruzada")
ax.set_xlim(1, EPOCAS)
ax.set_ylim(0, 1.2)
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
ax.yaxis.set_major_formatter(virgula)
fig.tight_layout()
fig.savefig(FIG / "curva_perda.pdf")
fig.savefig(FIG / "curva_perda.png", dpi=150)
plt.close(fig)

# Figura: fronteira de decisão (semente 0) e diagnóstico de semente não convergente
fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.6))
Wf, bf, Vf, cf = res[0][4]
g1, g2 = np.meshgrid(np.linspace(-0.3, 1.3, 300), np.linspace(-0.3, 1.3, 300))
G = np.c_[g1.ravel(), g2.ravel()]
Pg = forward(G, Wf, bf, Vf, cf)[1].reshape(g1.shape)
cs = axs[0].contourf(g1, g2, Pg, levels=np.linspace(0, 1, 11), cmap="Greys", alpha=0.75)
axs[0].contour(g1, g2, Pg, levels=[0.5], colors="black", linewidths=1.2)
for (a, bb), yy in zip(X, y.ravel()):
    axs[0].scatter(a, bb, s=60, marker="o" if yy == 1 else "s",
                   facecolor="white" if yy == 1 else "black", edgecolor="black", zorder=3)
axs[0].set_xlabel("$x_1$")
axs[0].set_ylabel("$x_2$")
axs[0].set_title("(a) Fronteira aprendida (semente 0)", fontsize=8.5)
axs[0].set_aspect("equal")
cb = fig.colorbar(cs, ax=axs[0], fraction=0.046, pad=0.04)
cb.set_label("$p$", fontsize=8)
cb.ax.tick_params(labelsize=7)

tl = np.arange(1, EPOCAS_LONGAS + 1)
presas = [s for s in curvas_diag if diag[str(s)]["acc_final"] < 1.0]
tardias = [s for s in curvas_diag if diag[str(s)]["acc_final"] == 1.0]
for k, s in enumerate(presas):
    axs[1].plot(tl, curvas_diag[s][0], color="black", lw=0.7,
                label=f"estagnadas ({len(presas)})" if k == 0 else None)
for k, s in enumerate(tardias):
    axs[1].plot(tl, curvas_diag[s][0], color="black", lw=1.2, ls=(0, (4, 2)),
                label=f"convergência tardia (semente {s})" if len(tardias) == 1 else
                ("convergência tardia" if k == 0 else None))
axs[1].plot(tl, hl0, color="0.6", lw=1.2, label="referência (semente 0)")
axs[1].axhline(np.log(2) / 2, color="0.4", lw=0.7, ls=":")
axs[1].text(3, np.log(2) / 2 * 0.55, r"$\ln(2)/2$", fontsize=7.5, color="0.25")
axs[1].axvline(EPOCAS, color="0.5", lw=0.7, ls=":")
axs[1].set_xscale("log")
axs[1].set_yscale("log")
axs[1].set_xlabel("Época (escala log)")
axs[1].set_ylabel("Entropia cruzada (log)")
axs[1].set_title("(b) Treino estendido", fontsize=8.5)
axs[1].legend(frameon=False, fontsize=6.8, loc="lower left")
for a in (axs[0],):
    a.xaxis.set_major_formatter(virgula)
    a.yaxis.set_major_formatter(virgula)
cb.ax.yaxis.set_major_formatter(virgula)
fig.tight_layout()
fig.savefig(FIG / "fronteira_diagnostico.pdf")
fig.savefig(FIG / "fronteira_diagnostico.png", dpi=150)
plt.close(fig)

with open(AQUI / "resultados.json", "w", encoding="utf-8") as f:
    json.dump(R, f, indent=2, ensure_ascii=False)

# Resumo no terminal
c = R["comparacao"]
print("ambiente:", R["ambiente"])
print(f"perda inicial {L0:.6f} -> {L1:.6f}; gradcheck max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
print(f"{len(SEMENTES_COMPARACAO)} sementes: perda {c['perda_media']:.6f} ± {c['perda_dp']:.6f}; "
      f"acc {c['acc_media']:.3f} ± {c['acc_dp']:.3f}; convergiram {c['n_convergiu']}; "
      f"nao: {c['sementes_nao_convergiu']}; dif max {c['dif_max_perda']:.3e}")
print("sensibilidade:", json.dumps(sens, indent=1))
print("diagnostico:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('perda', 'norma_grad', 'acc_final')} for k, v in diag.items()}, indent=1))
