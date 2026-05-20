"""
╔══════════════════════════════════════════════════════════════╗
║   DESAFIO 2 — SIMULATED ANNEALING + HILL CLIMBING           ║
║   Terreno discreto 1D — Comparação de quatro algoritmos     ║
╚══════════════════════════════════════════════════════════════╝

Algoritmos implementados:
  1. Simple Hill Climbing
  2. Steepest-Ascent Hill Climbing
  3. Stochastic Hill Climbing
  4. Simulated Annealing

Cada algoritmo retorna:
  - DataFrame com trajetória completa
  - Número de avaliações da função objetivo
  - Melhor ponto encontrado
"""

import math
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ──────────────────────────────────────────────────────────────
#  1. GERAÇÃO DO TERRENO DISCRETO
# ──────────────────────────────────────────────────────────────

def gerar_terreno(
    n_pontos: int = 101,
    n_picos: int = 5,
    rugosidade: float = 12.0,
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gera um terreno discreto 1D com múltiplos picos gaussianos
    e ruído de rugosidade, normalizado para [0, 1].

    Parâmetros
    ----------
    n_pontos   : número de posições discretas (padrão: 101, de 0 a 100)
    n_picos    : quantidade de picos gaussianos sobrepostos
    rugosidade : intensidade do ruído aleatório (0 = sem ruído)
    seed       : semente para reprodutibilidade

    Retorna
    -------
    terrain_x : array com as posições (0, 1, ..., n_pontos-1)
    terrain_y : array com os valores da função objetivo normalizados
    """
    rng = np.random.default_rng(seed)
    xs = np.arange(n_pontos, dtype=float)
    ys = np.zeros(n_pontos)

    for _ in range(n_picos):
        center = rng.uniform(0, n_pontos - 1)
        height = rng.uniform(0.4, 1.0)
        width  = rng.uniform(5, 20)
        ys += height * np.exp(-0.5 * ((xs - center) / width) ** 2)

    ys += rng.uniform(-1, 1, size=n_pontos) * rugosidade * 0.01

    ys = (ys - ys.min()) / (ys.max() - ys.min())
    return xs.astype(int), ys


# ──────────────────────────────────────────────────────────────
#  2. UTILITÁRIO DE VIZINHANÇA
# ──────────────────────────────────────────────────────────────

def get_neighbors(x: int, radius: int, terrain_x: np.ndarray) -> list[int]:
    """Retorna os pontos do terreno dentro do raio de vizinhança."""
    return [v for v in terrain_x if v != x and abs(v - x) <= radius]


# ──────────────────────────────────────────────────────────────
#  3. SIMPLE HILL CLIMBING
# ──────────────────────────────────────────────────────────────

def simple_hill_climbing(
    x0: int,
    terrain_x: np.ndarray,
    terrain_y: np.ndarray,
    max_rounds: int = 30,
    neighborhood_radius: int = 5,
    seed: int = 123
) -> tuple[pd.DataFrame, int, int]:
    """
    Simple Hill Climbing: aceita o primeiro vizinho aleatório que melhora.

    Retorna
    -------
    df      : DataFrame com a trajetória
    evals   : número de avaliações da função objetivo
    best_x  : melhor ponto encontrado
    """
    rng = random.Random(seed)
    x = x0
    score_atual = terrain_y[x]
    evals = 1
    rows = [{"rodada": 0, "x": x, "score": score_atual, "evento": "início"}]

    for r in range(1, max_rounds + 1):
        neighbors = get_neighbors(x, neighborhood_radius, terrain_x)
        if not neighbors:
            rows.append({"rodada": r, "x": x, "score": score_atual,
                         "evento": "parou: sem vizinhos"})
            break

        nx = rng.choice(neighbors)
        evals += 1
        score_nx = terrain_y[nx]

        if score_nx > score_atual:
            x, score_atual = nx, score_nx
            evento = "aceitou melhora"
        else:
            evento = "rejeitou"

        rows.append({"rodada": r, "x": x, "score": score_atual, "evento": evento})

        if r == max_rounds:
            rows[-1]["evento"] = "parou: máximo de rodadas"

    return pd.DataFrame(rows), evals, x


# ──────────────────────────────────────────────────────────────
#  4. STEEPEST-ASCENT HILL CLIMBING
# ──────────────────────────────────────────────────────────────

def steepest_ascent_hill_climbing(
    x0: int,
    terrain_x: np.ndarray,
    terrain_y: np.ndarray,
    max_rounds: int = 30,
    neighborhood_radius: int = 5,
    seed: int = 123
) -> tuple[pd.DataFrame, int, int]:
    """
    Steepest-Ascent Hill Climbing: avalia todos os vizinhos e aceita o melhor.

    Retorna
    -------
    df      : DataFrame com a trajetória
    evals   : número de avaliações da função objetivo
    best_x  : melhor ponto encontrado
    """
    x = x0
    score_atual = terrain_y[x]
    evals = 1
    rows = [{"rodada": 0, "x": x, "score": score_atual, "evento": "início"}]

    for r in range(1, max_rounds + 1):
        neighbors = get_neighbors(x, neighborhood_radius, terrain_x)
        if not neighbors:
            rows.append({"rodada": r, "x": x, "score": score_atual,
                         "evento": "parou: sem vizinhos"})
            break

        evals += len(neighbors)
        best_nb = max(neighbors, key=lambda v: terrain_y[v])

        if terrain_y[best_nb] > score_atual:
            x, score_atual = best_nb, terrain_y[best_nb]
            evento = "aceitou melhora"
        else:
            rows.append({"rodada": r, "x": x, "score": score_atual,
                         "evento": "parou: ótimo local"})
            break

        rows.append({"rodada": r, "x": x, "score": score_atual, "evento": evento})

        if r == max_rounds:
            rows[-1]["evento"] = "parou: máximo de rodadas"

    return pd.DataFrame(rows), evals, x


# ──────────────────────────────────────────────────────────────
#  5. STOCHASTIC HILL CLIMBING
# ──────────────────────────────────────────────────────────────

def stochastic_hill_climbing(
    x0: int,
    terrain_x: np.ndarray,
    terrain_y: np.ndarray,
    max_rounds: int = 30,
    neighborhood_radius: int = 5,
    seed: int = 123
) -> tuple[pd.DataFrame, int, int]:
    """
    Stochastic Hill Climbing: escolhe aleatoriamente entre os vizinhos melhores.

    Retorna
    -------
    df      : DataFrame com a trajetória
    evals   : número de avaliações da função objetivo
    best_x  : melhor ponto encontrado
    """
    rng = random.Random(seed)
    x = x0
    score_atual = terrain_y[x]
    evals = 1
    rows = [{"rodada": 0, "x": x, "score": score_atual, "evento": "início"}]

    for r in range(1, max_rounds + 1):
        melhores = [v for v in get_neighbors(x, neighborhood_radius, terrain_x)
                    if terrain_y[v] > score_atual]
        if not melhores:
            rows.append({"rodada": r, "x": x, "score": score_atual,
                         "evento": "parou: sem vizinhos melhores"})
            break

        evals += 1
        nx = rng.choice(melhores)
        x, score_atual = nx, terrain_y[nx]
        evento = "aceitou melhora"

        rows.append({"rodada": r, "x": x, "score": score_atual, "evento": evento})

        if r == max_rounds:
            rows[-1]["evento"] = "parou: máximo de rodadas"

    return pd.DataFrame(rows), evals, x


# ──────────────────────────────────────────────────────────────
#  6. SIMULATED ANNEALING
# ──────────────────────────────────────────────────────────────

def simulated_annealing(
    x0: int,
    terrain_x: np.ndarray,
    terrain_y: np.ndarray,
    max_rounds: int = 30,
    neighborhood_radius: int = 5,
    initial_temperature: float = 50.0,
    cooling_rate: float = 0.90,
    minimum_temperature: float = 0.05,
    seed: int = 123
) -> tuple[pd.DataFrame, int, int]:
    """
    Simulated Annealing para maximização de terreno discreto 1D.

    Em cada rodada:
      - Sorteia um vizinho aleatório
      - delta = score_vizinho - score_atual
      - Se delta > 0: aceita (melhora)
      - Se delta <= 0: aceita com probabilidade exp(delta / T)
      - Atualiza T = T * cooling_rate

    Para quando:
      - T < minimum_temperature, ou
      - max_rounds atingido

    Parâmetros
    ----------
    x0                   : ponto inicial da busca
    terrain_x            : posições discretas do terreno
    terrain_y            : valores da função objetivo
    max_rounds           : número máximo de rodadas
    neighborhood_radius  : raio da vizinhança
    initial_temperature  : temperatura inicial
    cooling_rate         : fator de resfriamento por rodada (ex: 0.90)
    minimum_temperature  : temperatura mínima para parar
    seed                 : semente para reprodutibilidade

    Retorna
    -------
    df      : DataFrame com colunas:
              rodada, x, score, temperatura, delta, probabilidade, evento
    evals   : número de avaliações da função objetivo
    best_x  : melhor ponto encontrado durante toda a busca
    """
    rng = random.Random(seed)
    x = x0
    score_atual = terrain_y[x]
    T = initial_temperature
    evals = 1
    best_x = x0
    best_score = score_atual

    rows = [{
        "rodada": 0,
        "x": x,
        "score": score_atual,
        "temperatura": round(T, 4),
        "delta": None,
        "probabilidade": None,
        "evento": "início"
    }]

    for r in range(1, max_rounds + 1):
        # Critério de parada por temperatura
        if T < minimum_temperature:
            rows[-1]["evento"] = "parou: temperatura mínima"
            break

        neighbors = get_neighbors(x, neighborhood_radius, terrain_x)
        if not neighbors:
            rows.append({
                "rodada": r, "x": x, "score": score_atual,
                "temperatura": round(T, 4), "delta": 0,
                "probabilidade": None, "evento": "parou: sem vizinhos"
            })
            break

        # Escolhe vizinho aleatório
        nx = rng.choice(neighbors)
        evals += 1
        score_nx = terrain_y[nx]
        delta = score_nx - score_atual

        # Regra de aceitação de Metropolis
        if delta > 0:
            prob = 1.0
            x, score_atual = nx, score_nx
            evento = "aceitou melhora"
        else:
            prob = math.exp(delta / T)
            if rng.random() < prob:
                x, score_atual = nx, score_nx
                evento = "aceitou piora"
            else:
                evento = "rejeitou piora"

        # Atualiza melhor global
        if score_atual > best_score:
            best_score = score_atual
            best_x = x

        rows.append({
            "rodada": r,
            "x": x,
            "score": round(score_atual, 6),
            "temperatura": round(T, 4),
            "delta": round(delta, 6),
            "probabilidade": round(prob, 6),
            "evento": evento
        })

        # Resfriamento
        T *= cooling_rate

        if r == max_rounds:
            rows[-1]["evento"] = "parou: máximo de rodadas"

    return pd.DataFrame(rows), evals, best_x


# ──────────────────────────────────────────────────────────────
#  7. EXECUÇÃO COMPARATIVA
# ──────────────────────────────────────────────────────────────

def run_comparison(
    terrain_seed: int = 42,
    search_seed: int = 123,
    n_peaks: int = 5,
    ruggedness: float = 12.0,
    x0: int = 10,
    max_rounds: int = 30,
    neighborhood_radius: int = 5,
    initial_temperature: float = 50.0,
    cooling_rate: float = 0.90,
    minimum_temperature: float = 0.05,
    plot: bool = True,
    verbose: bool = True
) -> dict:
    """
    Executa os quatro algoritmos no mesmo terreno e retorna resultados.

    Parâmetros
    ----------
    terrain_seed         : seed para geração do terreno
    search_seed          : seed para os algoritmos de busca
    n_peaks              : número de picos do terreno
    ruggedness           : rugosidade do terreno
    x0                   : ponto inicial da busca
    max_rounds           : rodadas máximas para todos os algoritmos
    neighborhood_radius  : raio de vizinhança
    initial_temperature  : temperatura inicial do SA
    cooling_rate         : taxa de resfriamento do SA
    minimum_temperature  : temperatura mínima do SA
    plot                 : se True, exibe os gráficos
    verbose              : se True, imprime tabela comparativa

    Retorna
    -------
    dict com chaves: terrain_x, terrain_y, global_best_x, global_best_score,
                     simple, steepest, stochastic, sa
    """
    terrain_x, terrain_y = gerar_terreno(
        n_pontos=101, n_picos=n_peaks, rugosidade=ruggedness, seed=terrain_seed
    )
    global_best_x = int(terrain_x[np.argmax(terrain_y)])
    global_best_score = terrain_y[global_best_x]

    shared_args = dict(
        terrain_x=terrain_x,
        terrain_y=terrain_y,
        max_rounds=max_rounds,
        neighborhood_radius=neighborhood_radius,
        seed=search_seed
    )

    df_simple,    evals_simple,    bx_simple    = simple_hill_climbing(x0, **shared_args)
    df_steepest,  evals_steepest,  bx_steepest  = steepest_ascent_hill_climbing(x0, **shared_args)
    df_stochastic,evals_stochastic,bx_stochastic= stochastic_hill_climbing(x0, **shared_args)
    df_sa,        evals_sa,        bx_sa        = simulated_annealing(
        x0, **shared_args,
        initial_temperature=initial_temperature,
        cooling_rate=cooling_rate,
        minimum_temperature=minimum_temperature
    )

    results = {
        "terrain_x": terrain_x,
        "terrain_y": terrain_y,
        "global_best_x": global_best_x,
        "global_best_score": global_best_score,
        "simple":     {"df": df_simple,     "evals": evals_simple,     "best_x": bx_simple,     "best_score": terrain_y[bx_simple]},
        "steepest":   {"df": df_steepest,   "evals": evals_steepest,   "best_x": bx_steepest,   "best_score": terrain_y[bx_steepest]},
        "stochastic": {"df": df_stochastic, "evals": evals_stochastic, "best_x": bx_stochastic, "best_score": terrain_y[bx_stochastic]},
        "sa":         {"df": df_sa,         "evals": evals_sa,         "best_x": bx_sa,         "best_score": terrain_y[bx_sa]},
    }

    if verbose:
        _print_summary(results)

    if plot:
        _plot_results(results, x0)

    return results


# ──────────────────────────────────────────────────────────────
#  8. SAÍDA TEXTUAL
# ──────────────────────────────────────────────────────────────

def _print_summary(results: dict):
    print("\n" + "═" * 68)
    print("  COMPARAÇÃO FINAL")
    print("═" * 68)
    print(f"  Ótimo global aproximado: x={results['global_best_x']}"
          f"  score={results['global_best_score']:.4f}")
    print("─" * 68)
    print(f"  {'Algoritmo':<30} {'Score final':>12} {'Avaliações':>11} {'x final':>8}")
    print("─" * 68)

    algos = [
        ("Simple HC",      results["simple"]),
        ("Steepest-Ascent HC", results["steepest"]),
        ("Stochastic HC",  results["stochastic"]),
        ("Simulated Annealing", results["sa"]),
    ]
    best_score = max(v["best_score"] for _, v in algos)

    for name, v in algos:
        marker = " ◄ melhor" if abs(v["best_score"] - best_score) < 1e-9 else ""
        print(f"  {name:<30} {v['best_score']:>12.4f} {v['evals']:>11,} {v['best_x']:>8}{marker}")
    print("═" * 68 + "\n")


# ──────────────────────────────────────────────────────────────
#  9. VISUALIZAÇÃO
# ──────────────────────────────────────────────────────────────

COLORS = {
    "simple":     "#3266AD",
    "steepest":   "#1D9E75",
    "stochastic": "#BA7517",
    "sa":         "#993556",
}

LABELS = {
    "simple":     "Simple HC",
    "steepest":   "Steepest-Ascent HC",
    "stochastic": "Stochastic HC",
    "sa":         "Simulated Annealing",
}


def _plot_results(results: dict, x0: int):
    terrain_x = results["terrain_x"]
    terrain_y = results["terrain_y"]
    gx = results["global_best_x"]
    gy = results["global_best_score"]

    fig, axes = plt.subplots(3, 1, figsize=(12, 12))
    fig.suptitle("Hill Climbing vs. Simulated Annealing — Terreno Discreto 1D",
                 fontsize=14, fontweight="bold", y=0.98)

    # ── Gráfico 1: Terreno + trajetórias ──────────────────────
    ax1 = axes[0]
    ax1.plot(terrain_x, terrain_y, color="#AAAAAA", lw=1.5,
             zorder=1, label="Terreno")
    ax1.scatter([gx], [gy], marker="*", s=300, color="gold",
                edgecolors="#555", zorder=10, label=f"Ótimo global (x={gx})")
    ax1.scatter([x0], [terrain_y[x0]], marker="^", s=120, color="#555",
                zorder=9, label=f"Ponto inicial (x={x0})")

    for key in ("simple", "steepest", "stochastic", "sa"):
        df = results[key]["df"]
        ax1.plot(df["x"], df["score"], "o-", color=COLORS[key],
                 lw=1.5, ms=4, alpha=0.85, label=LABELS[key], zorder=5)

    ax1.set_title("Trajetórias sobre o terreno", fontsize=11)
    ax1.set_xlabel("x (posição)")
    ax1.set_ylabel("f(x)")
    ax1.legend(fontsize=9, loc="upper right")
    ax1.set_xlim(-1, 101)
    ax1.set_ylim(-0.05, 1.15)

    # ── Gráfico 2: Convergência (melhor acumulado) ─────────────
    ax2 = axes[1]
    for key in ("simple", "steepest", "stochastic", "sa"):
        df = results[key]["df"]
        best_cumul = df["score"].cummax()
        ax2.plot(df["rodada"], best_cumul, "-", color=COLORS[key],
                 lw=2, label=LABELS[key])

    ax2.axhline(gy, color="gold", lw=1.2, ls="--", label="Ótimo global")
    ax2.set_title("Convergência — melhor score acumulado por rodada", fontsize=11)
    ax2.set_xlabel("Rodada")
    ax2.set_ylabel("Melhor f(x) encontrado")
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 1.1)

    # ── Gráfico 3: Temperatura do SA + eventos de piora ───────
    ax3 = axes[2]
    df_sa = results["sa"]["df"].dropna(subset=["temperatura"])

    ax3.plot(df_sa["rodada"], df_sa["temperatura"],
             color=COLORS["sa"], lw=2, label="Temperatura (SA)")
    ax3_r = ax3.twinx()

    # Marca eventos
    pioras    = df_sa[df_sa["evento"] == "aceitou piora"]
    rejeicoes = df_sa[df_sa["evento"] == "rejeitou piora"]

    ax3_r.scatter(pioras["rodada"], pioras["score"],
                  marker="v", color="#E24B4A", s=60, zorder=5,
                  label="Aceitou piora", alpha=0.8)
    ax3_r.scatter(rejeicoes["rodada"], rejeicoes["score"],
                  marker="x", color="#888", s=40, zorder=5,
                  label="Rejeitou piora", alpha=0.6)
    ax3_r.plot(df_sa["rodada"], df_sa["score"].cummax(),
               "--", color=COLORS["sa"], lw=1.5, alpha=0.6,
               label="Melhor score (SA)")
    ax3_r.set_ylabel("f(x)", color=COLORS["sa"])
    ax3_r.set_ylim(0, 1.1)

    ax3.set_title("Simulated Annealing — resfriamento e eventos por rodada", fontsize=11)
    ax3.set_xlabel("Rodada")
    ax3.set_ylabel("Temperatura", color=COLORS["sa"])

    linhas1, labels1 = ax3.get_legend_handles_labels()
    linhas2, labels2 = ax3_r.get_legend_handles_labels()
    ax3.legend(linhas1 + linhas2, labels1 + labels2, fontsize=9)

    plt.tight_layout()
    plt.savefig("comparacao_algoritmos.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Gráfico salvo em: comparacao_algoritmos.png\n")


# ──────────────────────────────────────────────────────────────
#  10. PONTO DE ENTRADA
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Configuração padrão ──────────────────────────────────
    resultados = run_comparison(
        terrain_seed=42,
        search_seed=123,
        n_peaks=5,
        ruggedness=12.0,
        x0=10,
        max_rounds=30,
        neighborhood_radius=5,
        # Parâmetros exclusivos do Simulated Annealing
        initial_temperature=50.0,
        cooling_rate=0.90,
        minimum_temperature=0.05,
        plot=True,
        verbose=True
    )

    # ── Inspecionar trajetória do SA ─────────────────────────
    print("Trajetória do Simulated Annealing (primeiras 15 linhas):")
    print(resultados["sa"]["df"].head(15).to_string(index=False))

    # ── Exemplo: experimento com temperatura mais alta ────────
    print("\n\n── Experimento: temperatura inicial alta (SA mais exploratório) ──")
    run_comparison(
        terrain_seed=42,
        search_seed=123,
        n_peaks=5,
        ruggedness=12.0,
        x0=10,
        max_rounds=60,
        neighborhood_radius=5,
        initial_temperature=200.0,
        cooling_rate=0.97,
        minimum_temperature=0.01,
        plot=False,
        verbose=True
    )
