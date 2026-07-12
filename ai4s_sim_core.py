"""
ai4s_sim_core.py

Revised AI4S research-data-sharing ABM core engine.

Revision rationale for the IPM review:
1. Governance parameters are no longer placed as direct outcome-determining terms.
   - mu affects dormancy only through payoff allocation, expected utility and fairness gaps.
   - kappa affects ties through dyadic coordination cost.
   - psi affects ties through observed reputation-signal visibility.
   - xi affects outcomes through residual risk and governance cost.
2. The model records all behavioral coefficients and role-specific attribute distributions.
3. Alternative value functions and grouped behavioral-sensitivity settings are supported.
4. Baseline configurations can be reused consistently across experiments with fixed seeds.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import networkx as nx
import numpy as np
import pandas as pd

# -----------------------------
# Constants and utilities
# -----------------------------

ROLE_P = "P"  # data provider
ROLE_M = "M"  # data processor / technical processing actor
ROLE_U = "U"  # data user / application actor

STATE_S = "S"  # susceptible / waiting
STATE_I = "I"  # active
STATE_D = "D"  # dormant

MODEL_VERSION = "3.0.1"
SYMBOL_MAP = {
    "xi": "trusted data space capability (ξ)",
    "mu": "risk compensation intensity (μ)",
    "lam": "targeted incentive intensity (λ)",
    "kappa": "standardization governance (κ)",
    "psi": "reputation-signal visibility and reliability (ψ)",
    "governance_cost_scale": "governance cost multiplier (s_c)",
    "net_utility": "single-period net utility (NU_t)",
    "cumulative_net_utility": "cumulative net utility (CNU_T)",
    "reputation": "actor reputation (ℛ_i(t))",
}

JOURNAL_PALETTE = {
    "blue": "#1f4e79",
    "teal": "#2a9d8f",
    "gold": "#b88a0f",
    "orange": "#d66a00",
    "red": "#b34d4b",
    "purple": "#7a5c88",
    "gray": "#7a7f87",
    "light_gray": "#e6e8eb",
}


def apply_journal_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "axes.grid": True,
            "grid.color": JOURNAL_PALETTE["light_gray"],
            "grid.linewidth": 0.7,
            "grid.alpha": 0.65,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "legend.frameon": False,
        }
    )


def beautify_axes(ax, use_grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(use_grid, axis="both")
    ax.tick_params(direction="out")


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -700.0))
    return z / (1.0 + z)


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def clip_range(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return float(a / b) if abs(b) > 1e-12 else float(default)


def cosine_similarity(v1: Sequence[float], v2: Sequence[float]) -> float:
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def theil_index(values: Sequence[float]) -> float:
    """Compute the Theil T index for non-negative allocations.

    The manuscript interprets the index as inequality in cumulative gross
    allocations. Net payoffs may be negative and are therefore not passed to
    this function. Avoiding an arbitrary location shift prevents the inequality
    measure from depending on the most negative observation.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    if np.any(arr < -1e-12):
        raise ValueError("Theil index requires non-negative allocations.")
    arr = np.maximum(arr, 0.0)
    mean = float(arr.mean())
    if mean <= 1e-12:
        return 0.0
    ratios = arr / mean
    positive = ratios > 0
    return float(np.sum(ratios[positive] * np.log(ratios[positive])) / arr.size) if np.any(positive) else 0.0


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class SimulationConfig:
    # ---- Network and simulation setup ----
    n_nodes: int = 500
    steps: int = 60
    reps: int = 20
    topology: str = "ws"  # ws / ba / er
    avg_degree: int = 4
    rewire_prob: float = 0.20
    seed_share: float = 0.03
    dormant_share: float = 0.00
    role_shares: Tuple[float, float, float] = (0.34, 0.33, 0.33)
    master_seed: int = 20250317
    allow_same_role_links: bool = False

    # ---- Value-generation function ----
    productivity_a: float = 1.20
    alpha: float = 0.34
    beta: float = 0.33
    gamma: float = 0.33
    value_function: str = "cd"  # cd / ces / additive
    ces_theta: float = -0.50
    value_weight_d: float = 1.0 / 3.0
    value_weight_m: float = 1.0 / 3.0
    value_weight_u: float = 1.0 / 3.0
    net_density_weight: float = 0.50
    net_clustering_weight: float = 0.50
    beta_coord_efficiency: float = 0.35
    beta_reputation_efficiency: float = 0.20

    # ---- Governance intensities ----
    xi: float = 0.60      # trusted data space capability
    mu: float = 0.25      # risk compensation intensity
    lam: float = 0.20     # targeted incentive intensity
    kappa: float = 0.35   # standardization governance
    psi: float = 0.30     # reputation signal visibility/reliability

    # ---- Residual risk and governance-cost mapping ----
    eta_xi: float = 1.40
    risk_loss_scale: float = 1.00
    cost_scale: float = 1.00
    governance_base_cost: float = 0.025
    governance_cost_scale: float = 1.00
    cost_xi: float = 0.020
    cost_mu: float = 0.012
    cost_lam: float = 0.010
    cost_kappa: float = 0.014
    cost_psi: float = 0.014
    incentive_budget_per_active: float = 0.040
    # backward-compatible field retained for existing scripts; not used directly
    governance_intensity_cost: float = 0.12

    # ---- Coordination-cost and reputation-signal mechanisms ----
    dyad_cost_weight: float = 0.25
    reputation_noise_sd: float = 0.00  # default 0 for deterministic reproducibility
    breach_base_prob: float = 0.06
    opportunism_weight: float = 0.45
    edge_add_scale: float = 0.08
    edge_remove_scale: float = 0.05
    candidate_pair_factor: float = 2.0

    # ---- Expected utility scaling ----
    utility_scale: float = 18.0
    rr_scale: float = 1.0
    cost_utility_weight: float = 0.80
    local_influence_weight: float = 0.50
    observed_rep_weight: float = 0.35
    fair_gap_weight: float = 0.70
    residual_risk_weight: float = 0.90
    coord_cost_weight: float = 0.60

    # ---- State-transition coefficients ----
    a0: float = -2.10
    a1: float = 1.60  # expected utility
    a2: float = 1.00  # local active influence
    a3: float = 0.90  # observed reputation
    a4: float = 0.90  # coordination cost

    b0: float = -1.85
    b1: float = 1.25  # expected utility, negative in equation
    b2: float = 1.40  # fairness gap
    b3: float = 1.00  # residual risk
    b4: float = 0.90  # cost
    b5: float = 0.90  # observed reputation, negative in equation

    c0: float = -1.75
    c1: float = 1.10  # expected utility
    c2: float = 0.90  # local active influence
    c3: float = 0.80  # observed reputation
    c4: float = 0.90  # residual risk, negative in equation
    c5: float = 0.70  # coordination cost, negative in equation

    # ---- Tie-formation and tie-dissolution coefficients ----
    phi0: float = -3.00
    phi1: float = 1.80  # functional complementarity
    phi2: float = 1.15  # observed reputation
    phi3: float = 0.80  # both active
    phi4: float = 0.70  # local embeddedness
    phi5: float = 1.10  # coordination cost, negative
    phi6: float = 0.80  # residual risk, negative

    delta0: float = -2.70
    delta1: float = 1.25  # breach risk
    delta2: float = 1.00  # fairness tension
    delta3: float = 1.10  # dormancy
    delta4: float = 0.90  # coordination cost
    delta5: float = 1.10  # observed reputation, negative

    # ---- Reputation updating ----
    tau_R: float = 0.25
    alpha_g: float = 0.45
    alpha_h: float = 0.40
    alpha_o: float = 0.35

    # ---- Functional complementarity ----
    omega_pm: float = 0.95
    omega_pu: float = 0.80
    omega_m_u: float = 0.90
    omega_rr: float = 0.35

    # ---- Payoff allocation and fairness expectation ----
    reputation_payoff_weight: float = 0.10
    fair_data_weight: float = 0.25
    fair_processing_weight: float = 0.25
    fair_application_weight: float = 0.25
    fair_risk_weight: float = 0.25

    # ---- Local coalition approximation ----
    # Exact local-unit/Shapley enumeration is expensive for large dynamic networks.
    # The default uses a fast local-neighborhood marginal-contribution proxy; set
    # use_triad_shapley=True only for small validation runs.
    use_triad_shapley: bool = False
    triad_pair_synergy: float = 0.15
    triad_full_synergy: float = 0.35

    # ---- Runtime controls ----
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.n_nodes < 3:
            raise ValueError("n_nodes must be at least 3.")
        if self.steps < 1 or self.reps < 1:
            raise ValueError("steps and reps must be positive.")
        if self.topology.lower() not in {"ws", "ba", "er"}:
            raise ValueError("topology must be one of: ws, ba, er.")
        if self.avg_degree < 1 or self.avg_degree >= self.n_nodes:
            raise ValueError("avg_degree must be in [1, n_nodes-1].")
        if self.topology.lower() == "ws" and self.avg_degree % 2 != 0:
            raise ValueError("Watts-Strogatz avg_degree must be even.")
        if not math.isclose(sum(self.role_shares), 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("role_shares must sum to 1.")
        for name in ("seed_share", "dormant_share", "xi", "mu", "lam", "kappa", "psi"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1].")
        if self.seed_share + self.dormant_share > 1.0:
            raise ValueError("seed_share + dormant_share cannot exceed 1.")
        if self.reputation_payoff_weight < 0 or self.mu + self.reputation_payoff_weight > 1.0 + 1e-12:
            raise ValueError("mu + reputation_payoff_weight must not exceed 1.")
        if min(self.alpha, self.beta, self.gamma) <= 0:
            raise ValueError("Cobb-Douglas elasticities must be positive.")
        if self.governance_cost_scale < 0:
            raise ValueError("governance_cost_scale must be non-negative.")


def make_baseline_config(**overrides) -> "SimulationConfig":
    """Create the single manuscript baseline and apply explicit overrides.

    All experiment scripts call this factory so baseline-equivalent scenarios
    cannot silently drift across figures.
    """
    cfg_dict = asdict(SimulationConfig())
    cfg_dict.update(overrides)
    return SimulationConfig(**cfg_dict)


def baseline_signature(cfg: Optional["SimulationConfig"] = None) -> Dict[str, object]:
    cfg = cfg or SimulationConfig()
    keys = [
        "n_nodes", "steps", "topology", "avg_degree", "rewire_prob",
        "seed_share", "dormant_share", "role_shares", "master_seed",
        "xi", "mu", "lam", "kappa", "psi", "governance_cost_scale",
        "value_function",
    ]
    values = asdict(cfg)
    return {key: values[key] for key in keys}


@dataclass
class SimulationSummary:
    rep: int
    final_active_ratio: float
    peak_active_ratio: float
    cumulative_net_utility: float
    cumulative_output: float
    final_density: float
    final_clustering: float
    final_cross_role_edge_ratio: float
    final_theil: float
    mean_provider_fair_gap: float
    mean_dormant_ratio: float
    time_to_20pct_active: Optional[int]
    time_to_50pct_active: Optional[int]


# -----------------------------
# Parameter documentation helpers
# -----------------------------

def attribute_distribution_table() -> pd.DataFrame:
    """Return role-specific attribute distributions, ranges, and expected means."""
    rows = []

    def add(role: str, attribute: str, symbol: str, distribution: str, lo: float, hi: float, mean: float, scaling: str = "none") -> None:
        rows.append(
            {
                "role": role,
                "attribute": attribute,
                "symbol": symbol,
                "distribution": distribution,
                "minimum_before_scaling": lo,
                "maximum_before_scaling": hi,
                "expected_mean_before_scaling": mean,
                "scaling": scaling,
            }
        )

    # Provider
    add("Provider", "data endowment", "d_i", "0.30 + 0.90*Beta(2,2)", 0.30, 1.20, 0.75)
    add("Provider", "processing capacity", "m_i", "Uniform(0.25,0.85)", 0.25, 0.85, 0.55)
    add("Provider", "application potential", "u_i", "Uniform(0.20,0.80)", 0.20, 0.80, 0.50)
    add("Provider", "risk exposure", "rho_i", "Uniform(0.60,1.00)", 0.60, 1.00, 0.80)
    add("Provider", "collaboration cost", "c_i", "Uniform(0.10,0.22)", 0.10, 0.22, 0.16, "multiply by cost_scale")
    add("Provider", "potential loss", "ell_i", "Uniform(0.90,1.40)", 0.90, 1.40, 1.15, "multiply by risk_loss_scale")
    add("Provider", "trust adaptability", "q_i", "Uniform(0.60,1.00)", 0.60, 1.00, 0.80)

    # Processor
    add("Processor", "data endowment", "d_i", "Uniform(0.25,0.75)", 0.25, 0.75, 0.50)
    add("Processor", "processing capacity", "m_i", "Uniform(0.80,1.50)", 0.80, 1.50, 1.15)
    add("Processor", "application potential", "u_i", "Uniform(0.30,0.90)", 0.30, 0.90, 0.60)
    add("Processor", "risk exposure", "rho_i", "Uniform(0.30,0.70)", 0.30, 0.70, 0.50)
    add("Processor", "collaboration cost", "c_i", "Uniform(0.08,0.18)", 0.08, 0.18, 0.13, "multiply by cost_scale")
    add("Processor", "potential loss", "ell_i", "Uniform(0.60,1.10)", 0.60, 1.10, 0.85, "multiply by risk_loss_scale")
    add("Processor", "trust adaptability", "q_i", "Uniform(0.40,0.90)", 0.40, 0.90, 0.65)

    # User
    add("User", "data endowment", "d_i", "Uniform(0.20,0.70)", 0.20, 0.70, 0.45)
    add("User", "processing capacity", "m_i", "Uniform(0.25,0.85)", 0.25, 0.85, 0.55)
    add("User", "application potential", "u_i", "Uniform(0.80,1.50)", 0.80, 1.50, 1.15)
    add("User", "risk exposure", "rho_i", "Uniform(0.10,0.45)", 0.10, 0.45, 0.275)
    add("User", "collaboration cost", "c_i", "Uniform(0.05,0.14)", 0.05, 0.14, 0.095, "multiply by cost_scale")
    add("User", "potential loss", "ell_i", "Uniform(0.35,0.90)", 0.35, 0.90, 0.625, "multiply by risk_loss_scale")
    add("User", "trust adaptability", "q_i", "Uniform(0.30,0.80)", 0.30, 0.80, 0.55)

    for role in ("Provider", "Processor", "User"):
        add(role, "initial reputation", "mathcal_R_i(0)", "Uniform(0.45,0.65)", 0.45, 0.65, 0.55)
    return pd.DataFrame(rows)


def coefficient_table(cfg: Optional[SimulationConfig] = None) -> pd.DataFrame:
    """Return all reported behavioral and cost coefficients for reproducibility."""
    if cfg is None:
        cfg = SimulationConfig()
    rows = []
    groups = {
        "activation": ["a0", "a1", "a2", "a3", "a4"],
        "dormancy": ["b0", "b1", "b2", "b3", "b4", "b5"],
        "reentry": ["c0", "c1", "c2", "c3", "c4", "c5"],
        "tie_formation": ["phi0", "phi1", "phi2", "phi3", "phi4", "phi5", "phi6"],
        "tie_dissolution": ["delta0", "delta1", "delta2", "delta3", "delta4", "delta5"],
        "reputation_update": ["tau_R", "alpha_g", "alpha_h", "alpha_o"],
        "risk_cost": ["eta_xi", "governance_base_cost", "cost_xi", "cost_mu", "cost_lam", "cost_kappa", "cost_psi", "incentive_budget_per_active"],
        "value_generation": ["productivity_a", "alpha", "beta", "gamma", "net_density_weight", "net_clustering_weight", "beta_coord_efficiency", "beta_reputation_efficiency"],
        "complementarity": ["omega_pm", "omega_pu", "omega_m_u", "omega_rr"],
    }
    values = asdict(cfg)
    for group, names in groups.items():
        for name in names:
            rows.append({"group": group, "parameter": name, "value": values[name]})
    return pd.DataFrame(rows)


def save_parameter_tables(out_dir: Path, cfg: Optional[SimulationConfig] = None) -> None:
    ensure_dir(out_dir)
    attribute_distribution_table().to_csv(out_dir / "role_attribute_distributions.csv", index=False, encoding="utf-8-sig")
    coefficient_table(cfg).to_csv(out_dir / "behavioral_coefficients.csv", index=False, encoding="utf-8-sig")


# -----------------------------
# Initialization
# -----------------------------

def _role_counts(n: int, shares: Tuple[float, float, float]) -> Dict[str, int]:
    raw = np.array(shares, dtype=float)
    raw = raw / raw.sum()
    counts = np.floor(raw * n).astype(int)
    while counts.sum() < n:
        counts[np.argmax(raw * n - counts)] += 1
    return {ROLE_P: int(counts[0]), ROLE_M: int(counts[1]), ROLE_U: int(counts[2])}


def initialize_graph(cfg: SimulationConfig, rng: np.random.Generator) -> nx.Graph:
    if cfg.topology.lower() == "ws":
        g = nx.watts_strogatz_graph(cfg.n_nodes, cfg.avg_degree, cfg.rewire_prob, seed=int(rng.integers(0, 1_000_000)))
    elif cfg.topology.lower() == "ba":
        m = max(1, cfg.avg_degree // 2)
        g = nx.barabasi_albert_graph(cfg.n_nodes, m, seed=int(rng.integers(0, 1_000_000)))
    elif cfg.topology.lower() == "er":
        p = cfg.avg_degree / max(cfg.n_nodes - 1, 1)
        g = nx.erdos_renyi_graph(cfg.n_nodes, p, seed=int(rng.integers(0, 1_000_000)))
    else:
        raise ValueError(f"Unknown topology: {cfg.topology}")

    counts = _role_counts(cfg.n_nodes, cfg.role_shares)
    roles = [ROLE_P] * counts[ROLE_P] + [ROLE_M] * counts[ROLE_M] + [ROLE_U] * counts[ROLE_U]
    rng.shuffle(roles)

    for i, role in enumerate(roles):
        if role == ROLE_P:
            d = float(rng.beta(2, 2)) * 0.9 + 0.3
            m = float(rng.uniform(0.25, 0.85))
            u = float(rng.uniform(0.20, 0.80))
            rho = float(rng.uniform(0.60, 1.00))
            base_cost = float(rng.uniform(0.10, 0.22))
            loss = float(rng.uniform(0.90, 1.40))
            q = float(rng.uniform(0.60, 1.00))
        elif role == ROLE_M:
            d = float(rng.uniform(0.25, 0.75))
            m = float(rng.uniform(0.80, 1.50))
            u = float(rng.uniform(0.30, 0.90))
            rho = float(rng.uniform(0.30, 0.70))
            base_cost = float(rng.uniform(0.08, 0.18))
            loss = float(rng.uniform(0.60, 1.10))
            q = float(rng.uniform(0.40, 0.90))
        else:
            d = float(rng.uniform(0.20, 0.70))
            m = float(rng.uniform(0.25, 0.85))
            u = float(rng.uniform(0.80, 1.50))
            rho = float(rng.uniform(0.10, 0.45))
            base_cost = float(rng.uniform(0.05, 0.14))
            loss = float(rng.uniform(0.35, 0.90))
            q = float(rng.uniform(0.30, 0.80))

        draw = rng.random()
        if draw < cfg.seed_share:
            state = STATE_I
        elif draw < cfg.seed_share + cfg.dormant_share:
            state = STATE_D
        else:
            state = STATE_S

        g.nodes[i].update(
            role=role,
            d=d,
            m=m,
            u=u,
            rho=rho,
            c=base_cost * cfg.cost_scale,
            loss=loss * cfg.risk_loss_scale,
            q=q,
            state=state,
            reputation=float(rng.uniform(0.45, 0.65)),
            fair_gap=0.0,
            net_payoff=0.0,
            gross_allocation=0.0,
            cumulative_net_payoff=0.0,
            cumulative_gross_allocation=0.0,
            eu=0.0,
            last_breach=0.0,
            observed_reputation=0.0,
            avg_coord_cost=0.0,
            residual_risk=0.0,
        )

    for u, v in g.edges():
        g.edges[u, v]["breach_score"] = 0.0
    return g


# -----------------------------
# Network statistics and intermediate constructs
# -----------------------------

def active_nodes(g: nx.Graph) -> List[int]:
    return [i for i, data in g.nodes(data=True) if data["state"] == STATE_I]


def dormant_nodes(g: nx.Graph) -> List[int]:
    return [i for i, data in g.nodes(data=True) if data["state"] == STATE_D]


def active_subgraph(g: nx.Graph) -> nx.Graph:
    return g.subgraph(active_nodes(g)).copy()


def compute_network_synergy(g_active: nx.Graph, cfg: SimulationConfig) -> Tuple[float, float, float]:
    n = g_active.number_of_nodes()
    if n <= 1:
        return 0.0, 0.0, 0.0
    density = float(nx.density(g_active))
    clustering = float(nx.average_clustering(g_active)) if g_active.number_of_edges() > 0 else 0.0
    net_t = cfg.net_density_weight * density + cfg.net_clustering_weight * clustering
    return density, clustering, net_t


def compute_cross_role_edge_ratio(g: nx.Graph) -> float:
    if g.number_of_edges() == 0:
        return 0.0
    cross = sum(1 for u, v in g.edges() if g.nodes[u]["role"] != g.nodes[v]["role"])
    return float(cross / g.number_of_edges())


def residual_risk(g: nx.Graph, cfg: SimulationConfig, i: int) -> float:
    data = g.nodes[i]
    rr = data["rho"] * data["loss"] * math.exp(-cfg.eta_xi * cfg.xi * data["q"])
    return float(max(0.0, rr))


def update_residual_risks(g: nx.Graph, cfg: SimulationConfig) -> None:
    for i in g.nodes():
        g.nodes[i]["residual_risk"] = residual_risk(g, cfg, i)


def average_reputation(g: nx.Graph) -> float:
    if g.number_of_nodes() == 0:
        return 0.0
    return float(np.mean([data["reputation"] for _, data in g.nodes(data=True)]))


def observed_reputation(g: nx.Graph, cfg: SimulationConfig, i: int) -> float:
    rep_bar = average_reputation(g)
    # deterministic by default; if reputation_noise_sd > 0, noise is added in refresh_intermediates using rng
    return clip01(cfg.psi * g.nodes[i]["reputation"] + (1.0 - cfg.psi) * rep_bar)


def baseline_mismatch(g: nx.Graph, i: int, j: int) -> float:
    di, dj = g.nodes[i], g.nodes[j]
    # role mismatch captures technical/semantic/procedural distance among functional roles
    role_pair = frozenset([di["role"], dj["role"]])
    if di["role"] == dj["role"]:
        role_mismatch = 0.35
    elif role_pair == frozenset([ROLE_P, ROLE_M]):
        role_mismatch = 0.42
    elif role_pair == frozenset([ROLE_M, ROLE_U]):
        role_mismatch = 0.40
    else:  # P-U may have greater semantic/application mismatch without processors
        role_mismatch = 0.55
    # capability distance adds actor-specific heterogeneity
    vi = np.array([di["d"], di["m"], di["u"]], dtype=float)
    vj = np.array([dj["d"], dj["m"], dj["u"]], dtype=float)
    cap_dist = float(np.mean(np.abs(vi - vj)) / 1.5)
    return clip01(0.70 * role_mismatch + 0.30 * cap_dist)


def coordination_cost(g: nx.Graph, cfg: SimulationConfig, i: int, j: int) -> float:
    delta = baseline_mismatch(g, i, j)
    actor_cost = 0.5 * (g.nodes[i]["c"] + g.nodes[j]["c"])
    return clip01((1.0 - cfg.kappa) * delta + cfg.dyad_cost_weight * actor_cost)


def refresh_intermediates(g: nx.Graph, cfg: SimulationConfig, rng: Optional[np.random.Generator] = None) -> None:
    update_residual_risks(g, cfg)
    rep_bar = average_reputation(g)
    for i in g.nodes():
        noise = 0.0
        if rng is not None and cfg.reputation_noise_sd > 0:
            noise = float(rng.normal(0.0, cfg.reputation_noise_sd))
        g.nodes[i]["observed_reputation"] = clip01(cfg.psi * g.nodes[i]["reputation"] + (1.0 - cfg.psi) * rep_bar + noise)

    for i in g.nodes():
        nbrs = list(g.neighbors(i))
        if nbrs:
            g.nodes[i]["avg_coord_cost"] = float(np.mean([coordination_cost(g, cfg, i, j) for j in nbrs]))
        else:
            # isolated actors face a moderate baseline coordination barrier
            g.nodes[i]["avg_coord_cost"] = clip01((1.0 - cfg.kappa) * 0.50 + cfg.dyad_cost_weight * g.nodes[i]["c"])


def mean_coordination_cost_active_edges(g: nx.Graph, cfg: SimulationConfig) -> float:
    actives = set(active_nodes(g))
    vals = [coordination_cost(g, cfg, i, j) for i, j in g.edges() if i in actives and j in actives]
    return float(np.mean(vals)) if vals else 0.5


def mean_observed_rep_active(g: nx.Graph) -> float:
    actives = active_nodes(g)
    return float(np.mean([g.nodes[i]["observed_reputation"] for i in actives])) if actives else average_reputation(g)


def compute_factor_stocks(g: nx.Graph) -> Tuple[float, float, float]:
    actives = active_nodes(g)
    denom = len(actives) + 1e-6
    D_t = sum(g.nodes[i]["d"] for i in actives) / denom
    M_t = sum(g.nodes[i]["m"] for i in actives) / denom
    U_t = sum(g.nodes[i]["u"] for i in actives) / denom
    return float(D_t), float(M_t), float(U_t)


def value_core(D: float, M: float, U: float, cfg: SimulationConfig) -> float:
    eps = 1e-6
    vf = cfg.value_function.lower()
    if vf in {"cd", "cobb", "cobb_douglas", "cobb-douglas"}:
        return float(cfg.productivity_a * (D + eps) ** cfg.alpha * (M + eps) ** cfg.beta * (U + eps) ** cfg.gamma)
    if vf == "ces":
        theta = cfg.ces_theta
        weights = np.array([cfg.value_weight_d, cfg.value_weight_m, cfg.value_weight_u], dtype=float)
        weights = weights / weights.sum()
        if abs(theta) < 1e-8:
            return float(cfg.productivity_a * math.exp(float(np.sum(weights * np.log(np.maximum([D, M, U], eps))))))
        inside = weights[0] * (D + eps) ** theta + weights[1] * (M + eps) ** theta + weights[2] * (U + eps) ** theta
        return float(cfg.productivity_a * max(inside, eps) ** (1.0 / theta))
    if vf == "additive":
        weights = np.array([cfg.value_weight_d, cfg.value_weight_m, cfg.value_weight_u], dtype=float)
        weights = weights / weights.sum()
        return float(cfg.productivity_a * (weights[0] * D + weights[1] * M + weights[2] * U))
    raise ValueError(f"Unknown value_function: {cfg.value_function}")


def governance_cost_components(g: nx.Graph, cfg: SimulationConfig, n_active: int) -> Dict[str, float]:
    """Return administrative governance cost and the funded incentive pool.

    The targeted-incentive transfer is explicitly budgeted, so λ cannot create
    actor payoffs without a corresponding system-level resource cost.
    """
    per_actor_admin = (
        cfg.governance_base_cost
        + cfg.cost_xi * cfg.xi ** 2
        + cfg.cost_mu * cfg.mu ** 2
        + cfg.cost_lam * cfg.lam ** 2
        + cfg.cost_kappa * cfg.kappa ** 2
        + cfg.cost_psi * cfg.psi ** 2
    )
    administrative_cost = cfg.governance_cost_scale * g.number_of_nodes() * per_actor_admin
    incentive_pool = cfg.governance_cost_scale * cfg.incentive_budget_per_active * cfg.lam * n_active
    return {
        "administrative_cost": float(administrative_cost),
        "incentive_pool": float(incentive_pool),
        "total_governance_cost": float(administrative_cost + incentive_pool),
    }


def compute_system_output_and_net_utility(g: nx.Graph, cfg: SimulationConfig) -> Dict[str, float]:
    refresh_intermediates(g, cfg, rng=None)
    actives = active_nodes(g)
    n_active = len(actives)
    g_active = active_subgraph(g)
    density, clustering, net_t = compute_network_synergy(g_active, cfg)
    D_t, M_t, U_t = compute_factor_stocks(g)
    avg_coord = mean_coordination_cost_active_edges(g, cfg)
    avg_obs_rep = mean_observed_rep_active(g)
    NS_t = 1.0 + cfg.net_density_weight * density + cfg.net_clustering_weight * clustering
    GE_t = 1.0 + cfg.beta_coord_efficiency * (1.0 - avg_coord) + cfg.beta_reputation_efficiency * avg_obs_rep

    if n_active == 0:
        V_t = 0.0
    else:
        V_t = n_active * value_core(D_t, M_t, U_t, cfg) * NS_t * GE_t

    total_cost = float(sum(g.nodes[i]["c"] for i in actives))
    total_rr = float(sum(g.nodes[i]["residual_risk"] for i in actives))
    cost_parts = governance_cost_components(g, cfg, n_active)
    GC_t = cost_parts["total_governance_cost"]
    NU_t = V_t - total_cost - total_rr - GC_t

    return {
        "n_active": float(n_active),
        "density": density,
        "clustering": clustering,
        "net_t": net_t,
        "D_t": D_t,
        "M_t": M_t,
        "U_t": U_t,
        "mean_rep": avg_obs_rep,
        "mean_raw_rep": average_reputation(g),
        "mean_coord_cost": avg_coord,
        "V_t": float(V_t),
        "NU_t": float(NU_t),
        "total_cost": total_cost,
        "residual_risk": total_rr,
        "governance_cost": GC_t,
        "administrative_governance_cost": cost_parts["administrative_cost"],
        "incentive_pool": cost_parts["incentive_pool"],
    }


# -----------------------------
# Local coalition and contribution approximation
# -----------------------------

def _node_role_vector(data: Dict[str, float]) -> Tuple[float, float, float]:
    return (float(data["d"]), float(data["m"]), float(data["u"]))


def find_valid_triads(g: nx.Graph) -> List[Tuple[int, int, int]]:
    triads = set()
    actives = set(active_nodes(g))
    for m in actives:
        if g.nodes[m]["role"] != ROLE_M:
            continue
        nbrs = [j for j in g.neighbors(m) if j in actives]
        p_candidates = [j for j in nbrs if g.nodes[j]["role"] == ROLE_P]
        u_candidates = [j for j in nbrs if g.nodes[j]["role"] == ROLE_U]
        for p in p_candidates:
            for u in u_candidates:
                if p != u:
                    # the processor-mediated P-M-U unit is sufficient; a direct P-U edge is not required
                    triads.add((p, m, u))
    return sorted(triads)


def coalition_value_for_subset(g: nx.Graph, members: Sequence[int], cfg: SimulationConfig) -> float:
    if len(members) == 0:
        return 0.0
    data = [g.nodes[i] for i in members]
    roles = {d["role"] for d in data}
    D = float(np.mean([d["d"] for d in data]))
    M = float(np.mean([d["m"] for d in data]))
    U = float(np.mean([d["u"] for d in data]))
    base = value_core(D, M, U, cfg)

    if len(members) == 1:
        return float(base)
    if len(members) == 2:
        rep = float(np.mean([d["observed_reputation"] for d in data]))
        comp = 0.5 + 0.5 * cosine_similarity(_node_role_vector(data[0]), _node_role_vector(data[1]))
        return float(base * (1.0 + cfg.triad_pair_synergy * comp + 0.05 * rep))

    rep = float(np.mean([d["observed_reputation"] for d in data]))
    comp_pairs = []
    for a in range(len(data)):
        for b in range(a + 1, len(data)):
            comp_pairs.append(0.5 + 0.5 * cosine_similarity(_node_role_vector(data[a]), _node_role_vector(data[b])))
    comp = float(np.mean(comp_pairs)) if comp_pairs else 0.0
    full_bonus = cfg.triad_full_synergy if roles == {ROLE_P, ROLE_M, ROLE_U} else cfg.triad_pair_synergy
    return float(base * (1.0 + full_bonus * comp + 0.08 * rep))


def shapley_for_triad(g: nx.Graph, triad: Tuple[int, int, int], cfg: SimulationConfig) -> Dict[int, float]:
    players = list(triad)
    n = len(players)
    result = {i: 0.0 for i in players}
    factorial = math.factorial
    for i in players:
        others = [x for x in players if x != i]
        subsets = [[], [others[0]], [others[1]], others]
        for subset in subsets:
            weight = factorial(len(subset)) * factorial(n - len(subset) - 1) / factorial(n)
            v_with = coalition_value_for_subset(g, subset + [i], cfg)
            v_without = coalition_value_for_subset(g, subset, cfg)
            result[i] += weight * (v_with - v_without)
    return result


def compute_normalized_baseline_shares(g: nx.Graph, cfg: SimulationConfig) -> Dict[int, float]:
    """Approximate normalized marginal contribution shares.

    The original implementation enumerated all local P-M-U triads and computed a
    Shapley approximation. That exact enumeration can become computationally
    expensive in repeated sensitivity experiments. The revised default uses a
    local-neighborhood contribution proxy: an actor's role-dominant capability is
    weighted by observed reputation and by the average functional complementarity
    of its active ties. This still captures the logic of local collaboration units
    while keeping all experiments reproducible and tractable.
    """
    actives = active_nodes(g)
    if not actives:
        return {}

    if getattr(cfg, "use_triad_shapley", False):
        raw = {i: 0.0 for i in actives}
        triads = find_valid_triads(g)[:3000]
        for triad in triads:
            shap = shapley_for_triad(g, triad, cfg)
            for i, val in shap.items():
                raw[i] += float(val)
        if triads and sum(raw.values()) > 1e-12:
            total = sum(max(v, 0.0) for v in raw.values())
            return {i: max(raw[i], 0.0) / total for i in actives}

    raw = {}
    active_set = set(actives)
    for i in actives:
        data = g.nodes[i]
        dominant = data["d"] if data["role"] == ROLE_P else data["m"] if data["role"] == ROLE_M else data["u"]
        active_nbrs = [j for j in g.neighbors(i) if j in active_set]
        if active_nbrs:
            comp = float(np.mean([pair_complementarity(g, i, j, cfg) for j in active_nbrs]))
            cross = float(np.mean([1.0 if g.nodes[i]["role"] != g.nodes[j]["role"] else 0.0 for j in active_nbrs]))
        else:
            comp = 0.0
            cross = 0.0
        raw[i] = max(0.0, dominant * (1.0 + 0.30 * comp + 0.20 * cross) + 0.10 * data["observed_reputation"])

    total = sum(raw.values())
    if total <= 1e-12:
        share = 1.0 / max(len(actives), 1)
        return {i: share for i in actives}
    return {i: raw[i] / total for i in actives}


# -----------------------------
# Payoff allocation, fairness and expected utility
# -----------------------------

def compute_expected_share(g: nx.Graph, cfg: SimulationConfig, actives: Sequence[int]) -> Dict[int, float]:
    raw = {}
    for i in actives:
        data = g.nodes[i]
        raw[i] = (
            cfg.fair_data_weight * data["d"]
            + cfg.fair_processing_weight * data["m"]
            + cfg.fair_application_weight * data["u"]
            + cfg.fair_risk_weight * data["rho"] * data["loss"]
            + 1e-9
        )
    total = sum(raw.values())
    fallback = 1.0 / max(len(actives), 1)
    return {i: safe_div(raw[i], total, default=fallback) for i in actives}


def compute_risk_share(g: nx.Graph, actives: Sequence[int]) -> Dict[int, float]:
    raw = {i: g.nodes[i]["rho"] * g.nodes[i]["loss"] + 1e-9 for i in actives}
    total = sum(raw.values())
    fallback = 1.0 / max(len(actives), 1)
    return {i: safe_div(raw[i], total, default=fallback) for i in actives}


def compute_reputation_share(g: nx.Graph, actives: Sequence[int]) -> Dict[int, float]:
    raw = {i: g.nodes[i]["observed_reputation"] + 1e-9 for i in actives}
    total = sum(raw.values())
    fallback = 1.0 / max(len(actives), 1)
    return {i: safe_div(raw[i], total, default=fallback) for i in actives}


def compute_bridge_indicator(g: nx.Graph, i: int) -> float:
    degree_norm = safe_div(g.degree(i), max(g.number_of_nodes() - 1, 1))
    nbr_roles = {g.nodes[j]["role"] for j in g.neighbors(i)}
    diversity = len(nbr_roles) / 3.0
    return clip01(2.5 * degree_norm * diversity)


def allocate_payoffs(g: nx.Graph, cfg: SimulationConfig, sys_stats: Dict[str, float]) -> None:
    actives = active_nodes(g)
    for i in g.nodes():
        g.nodes[i]["net_payoff"] = 0.0
        g.nodes[i]["gross_allocation"] = 0.0
        g.nodes[i]["fair_gap"] = 0.0

    if not actives:
        return

    V_t = max(sys_stats["V_t"], 0.0)
    incentive_pool = max(sys_stats.get("incentive_pool", 0.0), 0.0)
    base_share = compute_normalized_baseline_shares(g, cfg)
    risk_share = compute_risk_share(g, actives)
    rep_share = compute_reputation_share(g, actives)
    expected_share = compute_expected_share(g, cfg, actives)

    gamma_R = cfg.reputation_payoff_weight
    mu_eff = clip_range(cfg.mu, 0.0, max(0.0, 1.0 - gamma_R))
    base_weight = max(0.0, 1.0 - mu_eff - gamma_R)

    bridge_raw = {i: compute_bridge_indicator(g, i) for i in actives}
    bridge_total = sum(bridge_raw.values())
    if bridge_total <= 1e-12:
        bridge_share = {i: 1.0 / len(actives) for i in actives}
    else:
        bridge_share = {i: bridge_raw[i] / bridge_total for i in actives}

    distributable_total = V_t + incentive_pool
    for i in actives:
        allocation_share = base_weight * base_share[i] + mu_eff * risk_share[i] + gamma_R * rep_share[i]
        incentive_transfer = incentive_pool * bridge_share[i]
        gross_allocation = allocation_share * V_t + incentive_transfer
        actual_share = safe_div(gross_allocation, distributable_total, default=allocation_share)
        net_payoff = gross_allocation - g.nodes[i]["c"] - g.nodes[i]["residual_risk"]

        g.nodes[i]["payoff_share"] = float(actual_share)
        g.nodes[i]["expected_share"] = float(expected_share[i])
        g.nodes[i]["gross_allocation"] = float(gross_allocation)
        g.nodes[i]["net_payoff"] = float(net_payoff)
        g.nodes[i]["cumulative_gross_allocation"] += float(gross_allocation)
        g.nodes[i]["cumulative_net_payoff"] += float(net_payoff)
        g.nodes[i]["fair_gap"] = float(max(0.0, expected_share[i] - actual_share))


def compute_local_active_influence(g: nx.Graph, i: int) -> float:
    nbrs = list(g.neighbors(i))
    if not nbrs:
        return 0.0
    active_count = sum(1 for j in nbrs if g.nodes[j]["state"] == STATE_I)
    return float(active_count / len(nbrs))


def prospective_value_gain(g: nx.Graph, cfg: SimulationConfig, i: int, local_active: float) -> float:
    data = g.nodes[i]
    # role-dominant capability represents prospective contribution before activation
    dominant = data["d"] if data["role"] == ROLE_P else data["m"] if data["role"] == ROLE_M else data["u"]
    rep = data["observed_reputation"]
    avg_cc = data["avg_coord_cost"]
    return float(cfg.productivity_a * dominant * (1.0 + 0.6 * local_active) * (1.0 + 0.25 * rep) * (1.0 + 0.25 * (1.0 - avg_cc)))


def estimate_expected_utility(g: nx.Graph, cfg: SimulationConfig, i: int) -> float:
    data = g.nodes[i]
    L_it = compute_local_active_influence(g, i)
    z_i = compute_bridge_indicator(g, i)
    if data["state"] == STATE_I:
        raw = data["net_payoff"]
    else:
        expected_incentive = cfg.incentive_budget_per_active * cfg.lam * z_i
        raw = prospective_value_gain(g, cfg, i, L_it) - data["c"] - data["residual_risk"] + expected_incentive
    eu = (
        raw / max(cfg.utility_scale, 1e-9)
        + cfg.local_influence_weight * L_it
        + cfg.observed_rep_weight * data["observed_reputation"]
        - cfg.fair_gap_weight * data.get("fair_gap", 0.0)
        - cfg.residual_risk_weight * data["residual_risk"] / max(cfg.rr_scale, 1e-9)
        - cfg.coord_cost_weight * data["avg_coord_cost"]
    )
    data["eu"] = float(eu)
    return float(eu)


# -----------------------------
# State transitions
# -----------------------------

def apply_state_transitions(g: nx.Graph, cfg: SimulationConfig, sys_stats: Dict[str, float], rng: np.random.Generator) -> Dict[str, float]:
    current_states = {i: g.nodes[i]["state"] for i in g.nodes()}
    next_states: Dict[int, str] = {}

    for i in g.nodes():
        data = g.nodes[i]
        rep_obs = data["observed_reputation"]
        L_it = compute_local_active_influence(g, i)
        avg_cc = data["avg_coord_cost"]
        rr = data["residual_risk"] / max(cfg.rr_scale, 1e-9)
        eu = estimate_expected_utility(g, cfg, i)

        if current_states[i] == STATE_S:
            score = cfg.a0 + cfg.a1 * eu + cfg.a2 * L_it + cfg.a3 * rep_obs - cfg.a4 * avg_cc
            next_states[i] = STATE_I if rng.random() < clip01(sigmoid(score)) else STATE_S
        elif current_states[i] == STATE_I:
            # mu does not enter this equation directly; it works through payoff, EU and fairness gap.
            score = cfg.b0 - cfg.b1 * eu + cfg.b2 * data["fair_gap"] + cfg.b3 * rr + cfg.b4 * data["c"] - cfg.b5 * rep_obs
            next_states[i] = STATE_D if rng.random() < clip01(sigmoid(score)) else STATE_I
        else:
            score = cfg.c0 + cfg.c1 * eu + cfg.c2 * L_it + cfg.c3 * rep_obs - cfg.c4 * rr - cfg.c5 * avg_cc
            next_states[i] = STATE_S if rng.random() < clip01(sigmoid(score)) else STATE_D

    for i, st in next_states.items():
        g.nodes[i]["state"] = st

    return {
        "active_ratio": sum(1 for st in next_states.values() if st == STATE_I) / g.number_of_nodes(),
        "dormant_ratio": sum(1 for st in next_states.values() if st == STATE_D) / g.number_of_nodes(),
    }


# -----------------------------
# Tie dynamics and reputation updating
# -----------------------------

def pair_complementarity(g: nx.Graph, i: int, j: int, cfg: SimulationConfig) -> float:
    ri, rj = g.nodes[i]["role"], g.nodes[j]["role"]
    if ri == rj:
        role_comp = cfg.omega_rr
    else:
        pair = frozenset([ri, rj])
        if pair == frozenset([ROLE_P, ROLE_M]):
            role_comp = cfg.omega_pm
        elif pair == frozenset([ROLE_P, ROLE_U]):
            role_comp = cfg.omega_pu
        else:
            role_comp = cfg.omega_m_u
    attr_comp = 0.5 + 0.5 * cosine_similarity(_node_role_vector(g.nodes[i]), _node_role_vector(g.nodes[j]))
    return clip01(0.70 * role_comp + 0.30 * attr_comp)


def local_embeddedness(g: nx.Graph, i: int, j: int) -> float:
    ni, nj = set(g.neighbors(i)), set(g.neighbors(j))
    return float(len(ni & nj) / (len(ni | nj) + 1e-6))


def dyadic_observed_reputation(g: nx.Graph, i: int, j: int) -> float:
    return 0.5 * (g.nodes[i]["observed_reputation"] + g.nodes[j]["observed_reputation"])


def dyadic_residual_risk(g: nx.Graph, i: int, j: int) -> float:
    return 0.5 * (g.nodes[i]["residual_risk"] + g.nodes[j]["residual_risk"])


def update_edge_breach_scores(g: nx.Graph, cfg: SimulationConfig, rng: np.random.Generator) -> None:
    # breach events are mediated by residual risk and observed reputation, not directly by xi or psi.
    for u, v in g.edges():
        avg_rep_obs = dyadic_observed_reputation(g, u, v)
        avg_rr = dyadic_residual_risk(g, u, v)
        both_active = 1.0 if (g.nodes[u]["state"] == STATE_I and g.nodes[v]["state"] == STATE_I) else 0.0
        event_prob = cfg.breach_base_prob * (0.6 + avg_rr) * (1.05 - avg_rep_obs) * (0.6 + 0.4 * both_active)
        event = 1.0 if rng.random() < clip01(event_prob) else 0.0
        old = float(g.edges[u, v].get("breach_score", 0.0))
        g.edges[u, v]["breach_score"] = 0.75 * old + 0.25 * event


def pair_fair_tension(g: nx.Graph, i: int, j: int) -> float:
    return abs(float(g.nodes[i].get("fair_gap", 0.0)) - float(g.nodes[j].get("fair_gap", 0.0)))


def rewire_network(g: nx.Graph, cfg: SimulationConfig, rng: np.random.Generator) -> None:
    candidate_pairs: List[Tuple[int, int]] = []
    target_candidates = int(cfg.candidate_pair_factor * g.number_of_nodes())
    seen = set()
    max_attempts = max(1000, target_candidates * 20)
    attempts = 0

    while len(candidate_pairs) < target_candidates and attempts < max_attempts:
        attempts += 1
        i = int(rng.integers(0, g.number_of_nodes()))
        j = int(rng.integers(0, g.number_of_nodes()))
        if i == j:
            continue
        a, b = min(i, j), max(i, j)
        if (a, b) in seen or g.has_edge(a, b):
            continue
        if (not cfg.allow_same_role_links) and g.nodes[a]["role"] == g.nodes[b]["role"]:
            continue
        seen.add((a, b))
        candidate_pairs.append((a, b))

    for i, j in candidate_pairs:
        cc = coordination_cost(g, cfg, i, j)
        rr = dyadic_residual_risk(g, i, j)
        score = (
            cfg.phi0
            + cfg.phi1 * pair_complementarity(g, i, j, cfg)
            + cfg.phi2 * dyadic_observed_reputation(g, i, j)
            + cfg.phi3 * (1.0 if (g.nodes[i]["state"] == STATE_I and g.nodes[j]["state"] == STATE_I) else 0.0)
            + cfg.phi4 * local_embeddedness(g, i, j)
            - cfg.phi5 * cc
            - cfg.phi6 * rr / max(cfg.rr_scale, 1e-9)
        )
        p_add = clip01(sigmoid(score) * cfg.edge_add_scale)
        if rng.random() < p_add:
            g.add_edge(i, j, breach_score=0.0)

    remove_edges = []
    for i, j, edata in list(g.edges(data=True)):
        breach = float(edata.get("breach_score", 0.0))
        br = dyadic_residual_risk(g, i, j) / max(cfg.rr_scale, 1e-9) + cfg.opportunism_weight * breach
        ft = pair_fair_tension(g, i, j)
        z = 1.0 if (g.nodes[i]["state"] == STATE_D or g.nodes[j]["state"] == STATE_D) else 0.0
        cc = coordination_cost(g, cfg, i, j)
        rep_obs = dyadic_observed_reputation(g, i, j)
        score = cfg.delta0 + cfg.delta1 * br + cfg.delta2 * ft + cfg.delta3 * z + cfg.delta4 * cc - cfg.delta5 * rep_obs
        p_remove = clip01(sigmoid(score) * cfg.edge_remove_scale)
        if rng.random() < p_remove:
            remove_edges.append((i, j))
    g.remove_edges_from(remove_edges)


def update_reputations(g: nx.Graph, cfg: SimulationConfig) -> None:
    for i in g.nodes():
        data = g.nodes[i]
        old_rep = data["reputation"]
        dominant = data["d"] if data["role"] == ROLE_P else data["m"] if data["role"] == ROLE_M else data["u"]
        contribution = clip01(dominant / 1.5) if data["state"] == STATE_I else clip01(0.25 * dominant / 1.5)
        nbrs = list(g.neighbors(i))
        avg_breach = float(np.mean([g.edges[i, j].get("breach_score", 0.0) for j in nbrs])) if nbrs else 0.0
        compliance = clip01(1.0 - avg_breach)
        new_rep = (1.0 - cfg.tau_R) * old_rep + cfg.tau_R * (cfg.alpha_g * contribution + cfg.alpha_h * compliance - cfg.alpha_o * avg_breach)
        data["reputation"] = clip01(new_rep)
        data["last_breach"] = avg_breach


# -----------------------------
# One-step and repeated simulation
# -----------------------------

def run_one_step(g: nx.Graph, cfg: SimulationConfig, rng: np.random.Generator, t: int) -> Dict[str, float]:
    refresh_intermediates(g, cfg, rng=None)
    sys_stats = compute_system_output_and_net_utility(g, cfg)
    allocate_payoffs(g, cfg, sys_stats)
    state_stats = apply_state_transitions(g, cfg, sys_stats, rng)
    refresh_intermediates(g, cfg, rng=None)
    update_edge_breach_scores(g, cfg, rng)
    rewire_network(g, cfg, rng)
    update_reputations(g, cfg)

    refresh_intermediates(g, cfg, rng=None)
    g_active = active_subgraph(g)
    density, clustering, net_t = compute_network_synergy(g_active, cfg)
    active = active_nodes(g)
    dormant = dormant_nodes(g)
    cross_role_ratio = compute_cross_role_edge_ratio(g)
    cumulative_allocations = [g.nodes[i]["cumulative_gross_allocation"] for i in g.nodes()]
    theil = theil_index(cumulative_allocations)
    provider_fair_gaps = [g.nodes[i]["fair_gap"] for i in active if g.nodes[i]["role"] == ROLE_P]

    row = {
        "t": t,
        "active_ratio": len(active) / g.number_of_nodes(),
        "dormant_ratio": len(dormant) / g.number_of_nodes(),
        "output": sys_stats["V_t"],
        "net_utility": sys_stats["NU_t"],
        "density": density,
        "clustering": clustering,
        "net_t": net_t,
        "cross_role_edge_ratio": cross_role_ratio,
        "theil": theil,
        "provider_fair_gap": float(np.mean(provider_fair_gaps)) if provider_fair_gaps else 0.0,
        "mean_reputation": float(np.mean([g.nodes[i]["reputation"] for i in active])) if active else 0.0,
        "mean_observed_reputation": mean_observed_rep_active(g),
        "mean_coord_cost": mean_coordination_cost_active_edges(g, cfg),
        "residual_risk": sys_stats["residual_risk"],
        "governance_cost": sys_stats["governance_cost"],
        "n_edges": g.number_of_edges(),
        "n_active": len(active),
        "value_function": cfg.value_function,
    }
    row.update(state_stats)
    return row


def run_single_replication(cfg: SimulationConfig, rep: int = 0) -> Tuple[pd.DataFrame, SimulationSummary]:
    rng = np.random.default_rng(cfg.master_seed + rep * 1009)
    g = initialize_graph(cfg, rng)
    rows = [run_one_step(g, cfg, rng, t) for t in range(cfg.steps)]
    df = pd.DataFrame(rows)

    def first_time_over(threshold: float) -> Optional[int]:
        hits = df.index[df["active_ratio"] >= threshold].tolist()
        return int(hits[0]) if hits else None

    summary = SimulationSummary(
        rep=rep,
        final_active_ratio=float(df["active_ratio"].iloc[-1]),
        peak_active_ratio=float(df["active_ratio"].max()),
        cumulative_net_utility=float(df["net_utility"].sum()),
        cumulative_output=float(df["output"].sum()),
        final_density=float(df["density"].iloc[-1]),
        final_clustering=float(df["clustering"].iloc[-1]),
        final_cross_role_edge_ratio=float(df["cross_role_edge_ratio"].iloc[-1]),
        final_theil=float(df["theil"].iloc[-1]),
        mean_provider_fair_gap=float(df["provider_fair_gap"].mean()),
        mean_dormant_ratio=float(df["dormant_ratio"].mean()),
        time_to_20pct_active=first_time_over(0.20),
        time_to_50pct_active=first_time_over(0.50),
    )
    return df, summary


def _scenario_value(v):
    if isinstance(v, (list, tuple, dict)):
        return str(v)
    return v


def run_experiment_grid(base_cfg: SimulationConfig, scenarios: List[Tuple[str, Dict[str, float]]], out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dir(out_dir)
    save_parameter_tables(out_dir, base_cfg)
    panel_frames: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, float]] = []
    meta = {
        "model_version": MODEL_VERSION,
        "symbol_map": SYMBOL_MAP,
        "base_config": asdict(base_cfg),
        "baseline_signature": baseline_signature(base_cfg),
        "scenarios": scenarios,
        "state_codes": {"S": "waiting", "I": "active", "D": "dormant"},
    }
    (out_dir / "experiment_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "baseline_signature.json").write_text(json.dumps(baseline_signature(base_cfg), ensure_ascii=False, indent=2), encoding="utf-8")

    for scenario_name, updates in scenarios:
        cfg_dict = asdict(base_cfg)
        cfg_dict.update(updates)
        cfg = SimulationConfig(**cfg_dict)
        for rep in range(cfg.reps):
            panel_df, summary = run_single_replication(cfg, rep=rep)
            panel_df["scenario"] = scenario_name
            panel_df["rep"] = rep
            panel_df["rep_seed"] = cfg.master_seed + rep * 1009
            standard_fields = {
                "n_nodes": cfg.n_nodes,
                "steps": cfg.steps,
                "topology": cfg.topology,
                "xi": cfg.xi,
                "mu": cfg.mu,
                "lam": cfg.lam,
                "kappa": cfg.kappa,
                "psi": cfg.psi,
                "governance_cost_scale": cfg.governance_cost_scale,
                "value_function": cfg.value_function,
                "role_shares": str(cfg.role_shares),
            }
            for k, v in standard_fields.items():
                panel_df[k] = v
            panel_frames.append(panel_df)

            row = asdict(summary)
            row["scenario"] = scenario_name
            row["rep_seed"] = cfg.master_seed + rep * 1009
            row.update(standard_fields)
            summary_rows.append(row)

    panel_df = pd.concat(panel_frames, ignore_index=True) if panel_frames else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)
    panel_df.to_csv(out_dir / "panel_results.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out_dir / "summary_results.csv", index=False, encoding="utf-8-sig")
    return panel_df, summary_df


# -----------------------------
# Lifecycle policy schedules
# -----------------------------

def stage_from_t(t: int, steps: int) -> str:
    frac = (t + 1) / steps
    if frac <= 1 / 3:
        return "early"
    if frac <= 2 / 3:
        return "mid"
    return "late"


def apply_policy_schedule(cfg: SimulationConfig, policy_name: str, t: int) -> SimulationConfig:
    cfg_copy = SimulationConfig(**asdict(cfg))
    stage = stage_from_t(t, cfg.steps)

    if policy_name == "baseline_static":
        return cfg_copy
    if policy_name == "early_incentive":
        if stage == "early":
            cfg_copy.lam = 0.45
            cfg_copy.xi = 0.68
        elif stage == "mid":
            cfg_copy.lam = 0.20
            cfg_copy.xi = 0.60
        else:
            cfg_copy.lam = 0.10
            cfg_copy.kappa = 0.42
            cfg_copy.psi = 0.38
        return cfg_copy
    if policy_name == "late_reputation_standard":
        if stage == "early":
            cfg_copy.lam = 0.18
            cfg_copy.xi = 0.60
        elif stage == "mid":
            cfg_copy.kappa = 0.40
            cfg_copy.psi = 0.36
        else:
            cfg_copy.kappa = 0.58
            cfg_copy.psi = 0.55
            cfg_copy.lam = 0.10
        return cfg_copy
    if policy_name == "high_intensity":
        cfg_copy.xi = 0.85
        cfg_copy.mu = 0.50
        cfg_copy.lam = 0.50
        cfg_copy.kappa = 0.70
        cfg_copy.psi = 0.65
        cfg_copy.governance_cost_scale = max(cfg_copy.governance_cost_scale, 1.50)
        return cfg_copy
    if policy_name == "adaptive":
        return cfg_copy
    raise ValueError(f"Unknown policy_name: {policy_name}")


def run_single_replication_with_schedule(cfg: SimulationConfig, policy_name: str, rep: int = 0) -> Tuple[pd.DataFrame, SimulationSummary]:
    rng = np.random.default_rng(cfg.master_seed + rep * 1009)
    g = initialize_graph(cfg, rng)
    rows: List[Dict[str, float]] = []

    for t in range(cfg.steps):
        if policy_name == "adaptive":
            cfg_t = SimulationConfig(**asdict(cfg))
            if rows:
                prev_active = rows[-1]["active_ratio"]
                prev_dormant = rows[-1]["dormant_ratio"]
                if prev_active < 0.20:
                    cfg_t.lam = 0.45
                    cfg_t.xi = 0.68
                elif prev_dormant > 0.25:
                    cfg_t.xi = 0.72
                    cfg_t.mu = 0.35
                else:
                    cfg_t.kappa = 0.55
                    cfg_t.psi = 0.52
                    cfg_t.lam = 0.12
        else:
            cfg_t = apply_policy_schedule(cfg, policy_name, t)

        row = run_one_step(g, cfg_t, rng, t)
        row["policy_stage"] = stage_from_t(t, cfg.steps)
        row["xi"] = cfg_t.xi
        row["mu"] = cfg_t.mu
        row["lam"] = cfg_t.lam
        row["kappa"] = cfg_t.kappa
        row["psi"] = cfg_t.psi
        row["governance_cost_scale"] = cfg_t.governance_cost_scale
        rows.append(row)

    df = pd.DataFrame(rows)

    def first_time_over(threshold: float) -> Optional[int]:
        hits = df.index[df["active_ratio"] >= threshold].tolist()
        return int(hits[0]) if hits else None

    summary = SimulationSummary(
        rep=rep,
        final_active_ratio=float(df["active_ratio"].iloc[-1]),
        peak_active_ratio=float(df["active_ratio"].max()),
        cumulative_net_utility=float(df["net_utility"].sum()),
        cumulative_output=float(df["output"].sum()),
        final_density=float(df["density"].iloc[-1]),
        final_clustering=float(df["clustering"].iloc[-1]),
        final_cross_role_edge_ratio=float(df["cross_role_edge_ratio"].iloc[-1]),
        final_theil=float(df["theil"].iloc[-1]),
        mean_provider_fair_gap=float(df["provider_fair_gap"].mean()),
        mean_dormant_ratio=float(df["dormant_ratio"].mean()),
        time_to_20pct_active=first_time_over(0.20),
        time_to_50pct_active=first_time_over(0.50),
    )
    return df, summary


def save_config(cfg: SimulationConfig, out_file: Path) -> None:
    out_file.write_text(json.dumps({"model_version": MODEL_VERSION, "config": asdict(cfg)}, ensure_ascii=False, indent=2), encoding="utf-8")
