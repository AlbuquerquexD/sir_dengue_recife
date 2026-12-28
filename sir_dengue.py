"""
Modelo Compartimental SIR para a Propagação da Dengue (Estudo de Caso: Recife/PE)
Disciplina: 06280 - Mathematical-Computational Modeling Applied to Epidemiology (UFRPE - 2026.2)

Dependências: numpy, scipy, matplotlib
Execução: python sir_dengue.py
"""

import csv
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Parâmetros epidemiológicos e demográficos de referência
# ---------------------------------------------------------------------------
POP_RECIFE_2022 = 1_488_920  # IBGE, Censo Demográfico 2022
INFECTED_INIT = 10           # Casos infecciosos iniciais (I0)
RECOVERED_INIT = 0           # Recuperados/imunes iniciais (R0_comp)
DAYS = 180                   # Horizonte da simulação (dias)
INFECTIOUS_PERIOD = 5.0      # Período virêmico típico: 4-5 dias (OMS) -> gamma = 0.20 /dia
GAMMA = 1.0 / INFECTIOUS_PERIOD

# Cenários de número básico de reprodução efetivo (R0)
# Faixas baseadas em Sanches & Massad (2016) para Ribeirão Preto/SP (1,78-1,84 e 2,67)
# e um cenário hipotético de controle abaixo do limiar epidêmico (R0 < 1).
SCENARIOS = [
    {"nome": "Controle (R0 = 0,85)", "r0": 0.85, "cor": "#2a9d8f", "estilo": "--"},
    {"nome": "Moderado (R0 = 1,80)", "r0": 1.80, "cor": "#457b9d", "estilo": "-."},
    {"nome": "Base (R0 = 2,00)",     "r0": 2.00, "cor": "#1d3557", "estilo": "-"},
    {"nome": "Alto (R0 = 2,67)",     "r0": 2.67, "cor": "#e63946", "estilo": ":"},
]


def sir_ode(t: float, y: np.ndarray, n_pop: float, beta: float, gamma: float) -> list[float]:
    """Sistema de equações diferenciais ordinárias do modelo SIR sem dinâmica vital."""
    s, i, r = y
    ds_dt = -beta * s * i / n_pop
    di_dt = beta * s * i / n_pop - gamma * i
    dr_dt = gamma * i
    return [ds_dt, di_dt, dr_dt]


def run_sir(
    n_pop: int,
    i0: int,
    r0_comp: int,
    r0_basic: float,
    gamma: float,
    days: int,
    points_per_day: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Integra o modelo SIR via solve_ivp (RK45) e retorna (t, S, I, R, erro_conservacao)."""
    beta = r0_basic * gamma
    s0 = n_pop - i0 - r0_comp
    t_eval = np.linspace(0.0, float(days), days * points_per_day + 1)

    sol = solve_ivp(
        fun=sir_ode,
        t_span=(0.0, float(days)),
        y0=[float(s0), float(i0), float(r0_comp)],
        args=(float(n_pop), beta, gamma),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
    )

    if not sol.success:
        raise RuntimeError(f"Falha na integração numérica: {sol.message}")

    s, i, r = sol.y
    max_conservation_err = float(np.max(np.abs((s + i + r) - n_pop)))
    return sol.t, s, i, r, max_conservation_err


def analytical_metrics(r0_basic: float, s0_frac: float, i0_frac: float) -> tuple[float, float]:
    """
    Calcula métricas analíticas exatas (assumindo r(0) = 0):
      - Pico da fração infecciosa (i_max)
      - Tamanho final da epidemia (r_inf = 1 - s_inf)
    """
    if r0_basic * s0_frac > 1.0:
        i_max = 1.0 - (1.0 / r0_basic) * (1.0 + np.log(r0_basic * s0_frac))
    else:
        i_max = i0_frac

    # Raiz exata da equação transcendental: r_inf = 1 - s0 * exp(-R0 * r_inf)
    r_inf = float(brentq(lambda r: r - (1.0 - s0_frac * np.exp(-r0_basic * r)), 0.0, 1.0))
    return float(i_max), r_inf


def configure_plot_style() -> None:
    """Configura estética visual limpa compatível com periódicos científicos."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def plot_base_scenario(t: np.ndarray, s: np.ndarray, i: np.ndarray, r: np.ndarray, n_pop: int, r0_basic: float, out_path: Path) -> None:
    """Figura 1: Evolução temporal S(t), I(t), R(t) para o cenário base."""
    peak_idx = int(np.argmax(i))
    t_peak = t[peak_idx]
    i_peak_pct = 100.0 * i[peak_idx] / n_pop
    threshold_pct = 100.0 / r0_basic

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(t, 100.0 * s / n_pop, color="#457b9d", lw=2.2, label="Suscetíveis S(t)")
    ax.plot(t, 100.0 * i / n_pop, color="#e63946", lw=2.4, label="Infecciosos I(t)")
    ax.plot(t, 100.0 * r / n_pop, color="#2a9d8f", lw=2.2, label="Recuperados R(t)")

    ax.axhline(threshold_pct, color="#6c757d", ls=":", lw=1.4, label=f"Limiar S* = N/R0 ({threshold_pct:.1f}%)")
    ax.axvline(t_peak, color="#e63946", ls="--", lw=1.0, alpha=0.6)
    ax.scatter([t_peak], [i_peak_pct], color="#e63946", zorder=5, s=42)
    ax.annotate(
        f"Pico: {i_peak_pct:.1f}%\n(dia {t_peak:.1f})",
        xy=(t_peak, i_peak_pct),
        xytext=(t_peak + 10, i_peak_pct + 4),
        arrowprops=dict(arrowstyle="->", color="#444", lw=0.9),
        fontsize=8.8,
    )

    ax.set_title(f"Dinâmica SIR da Dengue — Cenário Base (R0 = {r0_basic:.2f}, N = {n_pop:,})".replace(",", "."))
    ax.set_xlabel("Tempo (dias)")
    ax.set_ylabel("Fração da população (%)")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 103)
    ax.legend(loc="center right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scenarios(results: dict, n_pop: int, out_path: Path) -> None:
    """Figura 2: Comparação entre cenários de R0 (prevalência e incidência acumulada)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharex=True)

    for sc in SCENARIOS:
        label = sc["nome"]
        t, _, i, r, _ = results[label]
        axes[0].plot(t, 100.0 * i / n_pop, color=sc["cor"], ls=sc["estilo"], lw=2.1, label=label)
        axes[1].plot(t, 100.0 * (i + r) / n_pop, color=sc["cor"], ls=sc["estilo"], lw=2.1, label=label)

    axes[0].set_title("(a) Infecciosos ativos I(t)")
    axes[0].set_xlabel("Tempo (dias)")
    axes[0].set_ylabel("População infecciosa (%)")

    axes[1].set_title("(b) Casos acumulados [I(t) + R(t)]")
    axes[1].set_xlabel("Tempo (dias)")
    axes[1].set_ylabel("Taxa de ataque acumulada (%)")
    axes[1].set_ylim(0, 103)

    axes[0].legend(frameon=True, framealpha=0.92, loc="upper right")
    fig.suptitle("Comparação de Cenários Epidemiológicos para Diferentes Valores de R0", y=1.02, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_validation(n_pop: int, i0: int, gamma: float, out_path: Path) -> None:
    """Figura 3: Validação numérica vs. solução analítica de Kermack-McKendrick."""
    r0_grid = np.linspace(0.8, 3.5, 46)
    s0_frac = (n_pop - i0) / n_pop
    i0_frac = i0 / n_pop

    num_peak, num_final = [], []
    ana_peak, ana_final = [], []

    for r0_val in r0_grid:
        _, _, i, r, _ = run_sir(n_pop, i0, 0, float(r0_val), gamma, days=400, points_per_day=5)
        num_peak.append(100.0 * np.max(i) / n_pop)
        num_final.append(100.0 * r[-1] / n_pop)

        p_a, f_a = analytical_metrics(float(r0_val), s0_frac, i0_frac)
        ana_peak.append(100.0 * p_a)
        ana_final.append(100.0 * f_a)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(r0_grid, ana_final, color="#1d3557", lw=2.0, label="Taxa de ataque final (analítica)")
    ax.scatter(r0_grid[::2], num_final[::2], color="#457b9d", s=26, zorder=4, label="Taxa de ataque final (RK45)")

    ax.plot(r0_grid, ana_peak, color="#e63946", lw=2.0, label="Pico de infecciosos (analítico)")
    ax.scatter(r0_grid[::2], num_peak[::2], color="#f4a261", edgecolor="#b5171e", s=26, zorder=4, label="Pico de infecciosos (RK45)")

    ax.axvline(1.0, color="#6c757d", ls="--", lw=1.2, label="Limiar epidêmico (R0 = 1)")
    ax.set_title("Análise de Sensibilidade e Validação Numérico-Analítica em Função de R0")
    ax.set_xlabel("Número básico de reprodução (R0)")
    ax.set_ylabel("Fração da população (%)")
    ax.set_xlim(0.8, 3.5)
    ax.set_ylim(0, 103)
    ax.legend(loc="center right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_dir = Path("figuras")
    res_dir = Path("resultados")
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    configure_plot_style()

    s0_frac = (POP_RECIFE_2022 - INFECTED_INIT - RECOVERED_INIT) / POP_RECIFE_2022
    i0_frac = INFECTED_INIT / POP_RECIFE_2022

    results = {}
    summary_rows = []

    print("=" * 98)
    print(f"Simulação SIR — Dengue em Recife/PE (N = {POP_RECIFE_2022:,} hab., I0 = {INFECTED_INIT}, gamma = {GAMMA:.2f} /dia)".replace(",", "."))
    print("=" * 98)
    print(f"{'Cenário':<22} {'beta':>6} {'Pico I(t)':>12} {'Dia pico':>9} {'% Pico':>8} {'% Final num':>12} {'% Final ana':>12} {'Erro |S+I+R-N|':>15}")
    print("-" * 98)

    for sc in SCENARIOS:
        r0_val = sc["r0"]
        beta = r0_val * GAMMA
        # Horizonte ampliado na coleta de tamanho final assintótico
        t_long, _, _, r_long, _ = run_sir(POP_RECIFE_2022, INFECTED_INIT, RECOVERED_INIT, r0_val, GAMMA, days=400)
        t, s, i, r, cons_err = run_sir(POP_RECIFE_2022, INFECTED_INIT, RECOVERED_INIT, r0_val, GAMMA, days=DAYS)

        results[sc["nome"]] = (t, s, i, r, cons_err)

        peak_idx = int(np.argmax(i))
        i_peak = float(i[peak_idx])
        day_peak = float(t[peak_idx])
        pct_peak = 100.0 * i_peak / POP_RECIFE_2022
        pct_final_num = 100.0 * float(r_long[-1]) / POP_RECIFE_2022
        ana_peak_frac, ana_final_frac = analytical_metrics(r0_val, s0_frac, i0_frac)
        pct_final_ana = 100.0 * ana_final_frac
        hit_pct = max(0.0, 100.0 * (1.0 - 1.0 / r0_val))

        print(
            f"{sc['nome']:<22} {beta:6.3f} {i_peak:12.0f} {day_peak:9.1f} "
            f"{pct_peak:7.2f}% {pct_final_num:11.2f}% {pct_final_ana:11.2f}% {cons_err:15.2e}"
        )

        summary_rows.append({
            "cenario": sc["nome"],
            "R0": f"{r0_val:.2f}",
            "beta_dia": f"{beta:.3f}",
            "gamma_dia": f"{GAMMA:.3f}",
            "pico_I_pessoas": f"{i_peak:.0f}",
            "pico_I_pct": f"{pct_peak:.2f}",
            "pico_analitico_pct": f"{100.0 * ana_peak_frac:.2f}",
            "dia_pico": f"{day_peak:.1f}",
            "taxa_ataque_final_num_pct": f"{pct_final_num:.2f}",
            "taxa_ataque_final_ana_pct": f"{pct_final_ana:.2f}",
            "imunidade_coletiva_pct": f"{hit_pct:.2f}",
            "erro_max_conservacao": f"{cons_err:.2e}",
        })

    csv_path = res_dir / "resumo_cenarios.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    base_name = "Base (R0 = 2,00)"
    t_b, s_b, i_b, r_b, _ = results[base_name]
    plot_base_scenario(t_b, s_b, i_b, r_b, POP_RECIFE_2022, 2.00, fig_dir / "fig1_sir_recife_base.png")
    plot_scenarios(results, POP_RECIFE_2022, fig_dir / "fig2_cenarios_r0.png")
    plot_sensitivity_validation(POP_RECIFE_2022, INFECTED_INIT, GAMMA, fig_dir / "fig3_sensibilidade_analitica.png")

    print("=" * 98)
    print(f"Arquivos salvos em: {fig_dir.resolve()} e {csv_path.resolve()}")


if __name__ == "__main__":
    main()