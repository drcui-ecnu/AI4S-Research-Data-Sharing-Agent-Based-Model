## AI4S Research Data Sharing Agent-Based Model

**Associated manuscript:** *Governing sustained collaborative reuse of research data: An agent-based model in the context of AI for Science*

## Contents

1. Repository purpose
2. Conceptual scope
3. Actors, states, and network
4. Governance mechanisms
5. Value generation and allocation
6. Participation, ties, and reputation
7. Simulation sequence
8. Baseline configuration
9. Experiment suite
10. Installation and execution
11. Output files and figure generation
12. Symbol conventions
13. Reproducibility and validation
14. Interpretation and limitations
15. GitHub release checklist

## 1. Repository purpose

This repository provides the computational implementation used to examine sustained collaborative reuse of research data in AI for Science. It includes the core agent-based model, eight experiment scripts, figure-generation utilities, sensitivity and robustness procedures, technical checks, metadata exports, and an optional interface for comparing simulation patterns with externally documented targets.

The model is intended for comparative scenario analysis. It represents how heterogeneous actors adjust participation and collaborative relationships under different governance arrangements. The numerical outputs are conditional on the specified parameters and structural assumptions.

## 2. Conceptual scope

Research data reuse is represented as a functionally interdependent process involving three roles:

- data providers supply research data and documentation;
- data processors contribute cleaning, integration, computation, and model-adaptation capacity;
- data users convert processed data and analytical outputs into scientific or application value.

The model captures repeated participation rather than a one-time disclosure decision. Actors can enter, remain active, become dormant, and return. Collaborative ties also evolve, allowing participation and network structure to influence each other over time.

The main outcomes are sustained participation, dormancy, cross-role connectivity, distributive balance, cumulative output, and cumulative net utility.

## 3. Actors, states, and network

### 3.1 Actor attributes

Each actor is assigned:

- data endowment $d_i$;
- processing capacity $m_i$;
- application potential $u_i$;
- collaboration cost $c_i$;
- risk exposure $\rho_i$;
- potential loss $\ell_i$;
- adaptability to trusted governance $q_i$;
- reputation $\mathcal{R}_i(t)$.

All actors have all capability attributes. Role-specific distributions make one capability dominant on average while preserving within-role heterogeneity.

### 3.2 Participation states

The state variable takes one of three values:

- waiting $S$;
- active $I$;
- dormant $D$.

State transitions are probabilistic and reversible. Waiting actors may become active, active actors may become dormant, and dormant actors may return to the waiting state.

### 3.3 Collaboration network

The network is undirected and dynamic. Nodes are actors and edges are reciprocal collaborative ties. The baseline uses a Watts–Strogatz small-world network. Barabási–Albert and Erdős–Rényi structures are included in the robustness analysis.

At each period, selected nonedges are evaluated for formation and existing ties are evaluated for dissolution. Under the baseline configuration, newly evaluated pairs belong to different functional roles.

## 4. Governance mechanisms

The model includes five governance variables.

### 4.1 Trusted data space capability

Trusted data space capability $\xi$ attenuates actor-level residual risk. Residual risk is calculated as:

$$
RR_i(t)=\rho_i\ell_i\exp[-\eta_{\xi}\xi_tq_i].
$$

The exponential form keeps residual risk non-negative and represents diminishing marginal attenuation.

### 4.2 Risk compensation

Risk compensation $\mu$ changes the composition of payoff allocation. It increases the weight assigned to a normalized risk-based share and influences participation through received allocation, fairness evaluation, and expected utility.

### 4.3 Targeted incentives

Targeted incentive intensity $\lambda$ determines the size of a funded pool distributed among active actors according to bridging scores. Bridging scores combine normalized degree and role diversity.

### 4.4 Standardization governance

Standardization $\kappa$ reduces the mismatch-related component of dyadic coordination cost. Coordination cost combines role-pair mismatch, capability distance, and actor-specific collaboration costs.

### 4.5 Reputation governance

Reputation-signal visibility $\psi$ determines how strongly observed reputation reflects actor-specific reputation rather than the population mean. Higher values preserve more information about differences among actors.

## 5. Value generation and allocation

### 5.1 Functional inputs

The active population supplies average data, processing, and application inputs:

$$
D_t=\frac{1}{n_t+\varepsilon}\sum_{i\in\mathcal{A}_t}d_i,
$$

$$
M_t=\frac{1}{n_t+\varepsilon}\sum_{i\in\mathcal{A}_t}m_i,
$$

$$
U_t=\frac{1}{n_t+\varepsilon}\sum_{i\in\mathcal{A}_t}u_i.
$$

### 5.2 Output

The baseline output function is Cobb–Douglas:

$$
V_t=n_tA_0(D_t+\varepsilon)^{\alpha_D}(M_t+\varepsilon)^{\alpha_M}(U_t+\varepsilon)^{\alpha_U}NS_tGE_t.
$$

$NS_t$ summarizes active-network density and clustering. $GE_t$ summarizes coordination efficiency and observed reputation. CES and additive functions are available for robustness analysis.

### 5.3 System net utility

Period net utility subtracts collaboration costs, residual risk losses, and governance expenditure from system output. Cumulative net utility is the sum across the simulation horizon.

### 5.4 Allocation

Generated value is allocated using a weighted combination of:

- local contribution share;
- risk-weighted share;
- reputation-weighted share.

The local contribution proxy combines role-dominant capability, functional complementarity, cross-role reach, and observed reliability. This approximation allows allocation to be recalculated efficiently as actor states and network ties change.

### 5.5 Fairness and inequality

Each active actor compares the received allocation share with an expected share based on data, processing, application, and risk attributes. The fairness gap is positive only when the received share is below the reference share.

The Theil index is calculated from cumulative non-negative gross allocations. It captures inequality arising from both unequal participation duration and unequal allocation among participants.

## 6. Participation, ties, and reputation

### 6.1 Expected utility

Expected utility combines:

- realized or prospective return;
- local active influence;
- observed reputation;
- fairness gap;
- residual risk;
- coordination cost.

Waiting and dormant actors use a prospective return signal because they do not receive current-period active allocations.

### 6.2 State transitions

Three logistic equations govern:

- waiting to active;
- active to dormant;
- dormant to waiting.

Transition coefficients are stored in the configuration as `a0`–`a4`, `b0`–`b5`, and `c0`–`c5`.

### 6.3 Tie formation

Tie formation depends on:

- functional complementarity;
- observed dyadic reputation;
- joint activity;
- local embeddedness;
- coordination cost;
- residual risk.

The coefficients are stored as `phi0`–`phi6`.

### 6.4 Tie dissolution

Tie dissolution depends on:

- breach risk;
- fairness tension;
- dormancy;
- coordination cost;
- observed reputation.

The coefficients are stored as `delta0`–`delta5`.

### 6.5 Reputation updating

Reputation is partially adjusted toward current contribution and compliance performance. Breach exposure lowers the target reputation. Partial adjustment allows repeated behavior to accumulate while limiting abrupt changes after a single period.

## 7. Simulation sequence

Each period is processed in the following order:

1. calculate current residual risk;
2. calculate coordination costs and observed reputation signals;
3. identify active actors and compute system output;
4. compute system net utility and governance expenditure;
5. allocate generated value and targeted incentives;
6. calculate fairness gaps and expected utility;
7. draw and synchronously apply participation-state transitions;
8. update breach events and histories;
9. form and dissolve network ties;
10. update reputations.

Value and utility at period $t$ are based on the beginning-of-period state. State, tie, and reputation updates define the configuration entering period $t+1$.

## 8. Baseline configuration

The shared baseline is generated by `make_baseline_config()`.

| Component | Baseline |
|---|---:|
| Population | 500 actors |
| Horizon | 60 periods |
| Replications | 20 |
| Network | Watts–Strogatz |
| Mean degree | 4 |
| Rewiring probability | 0.20 |
| Initial active share | 0.03 |
| Initial dormant share | 0 |
| Role proportions | 0.34 / 0.33 / 0.33 |
| Master seed | 20250317 |
| $\xi$ | 0.60 |
| $\mu$ | 0.25 |
| $\lambda$ | 0.20 |
| $\kappa$ | 0.35 |
| $\psi$ | 0.30 |

The full parameter set is exported in `behavioral_coefficients.csv` and documented in `SYMBOLS.md`.

## 9. Experiment suite

### Experiment 1: trusted data space capability

`exp1_tds_capability.py` scans $\xi$ from 0.20 to 0.90. It records participation trajectories, peak and final activity, period utility, and cumulative net utility.

### Experiment 2: risk compensation

`exp2_fairness_compensation.py` scans $\mu$ from 0.00 to 0.60. It records provider fairness gaps, the Theil index, dormancy, and cumulative net utility.

### Experiment 3: standardization and reputation

`exp3_standardization_reputation.py` evaluates a $5\times5$ grid of $\kappa$ and $\psi$. It generates heatmaps for network density, cross-role connectivity, final activity, and cumulative net utility, plus a supplementary clustering figure and descriptive interaction contrasts.

### Experiment 4: lifecycle governance

`exp4_lifecycle_governance.py` compares static, early-incentive, late-embeddedness, adaptive, and high-intensity portfolios. It also varies the governance cost multiplier under the adaptive portfolio.

### Experiment 5: structural robustness

`exp5_robustness_checks.py` changes topology, network size, initial active share, and role composition. Per-capita cumulative utility is reported for scale comparisons.

### Experiment 6: parameter sensitivity

`exp6_behavioral_sensitivity.py` performs grouped and one-at-a-time changes at 80% and 120% of baseline values. The grouped analysis covers state, tie, cost, and reputation-updating coefficients. The one-at-a-time figure uses manuscript symbols.

### Experiment 7: value functions

`exp7_value_function_checks.py` compares Cobb–Douglas, CES, and additive value functions under balanced, provider-heavy, and user-heavy role compositions.

### Experiment 8: targeted incentives

`exp8_targeted_incentive.py` scans $\lambda$ from 0.00 to 0.60 and records participation, cross-role connectivity, and cumulative net utility.

## 10. Installation and execution

### 10.1 Create an environment

```bash
python -m venv .venv
```

```bash
# Windows
.venv\Scripts\activate
```

```bash
# macOS or Linux
source .venv/bin/activate
```

### 10.2 Install packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 10.3 Run tests

```bash
python run_tests.py
```

### 10.4 Quick run

```bash
python run_all_experiments.py --quick --out_root quick_results
```

### 10.5 Full run

```bash
python run_all_experiments.py --out_root results_all_v3
```

### 10.6 Individual run

```bash
python exp6_behavioral_sensitivity.py --out_dir results_exp6
```

Experiment 6 accepts `--oat_reps` in addition to the common options.

## 11. Output files and figure generation

The shared scenario runner writes period-level and replication-level results, coefficient settings, role distributions, metadata, and a baseline signature. Each experiment also writes an aggregated summary and one or more figures.

Publication figures are saved as PNG and PDF. Main output basenames are:

- `fig_exp1_tds_capability_panel`
- `fig_exp2_fairness_compensation_panel`
- `fig_exp8_targeted_incentive_panel`
- `fig_exp3_standardization_reputation_panel`
- `fig_exp4_lifecycle_governance_panel`
- `fig_exp5_robustness_panel`
- `fig_exp6_grouped_sensitivity_panel`
- `fig_exp7_value_function_checks_panel`

Supplementary figures are generated for dormant trajectories, clustering, and one-at-a-time sensitivity.

## 12. Symbol conventions

`SYMBOLS.md` is the authoritative mapping between manuscript notation and code fields. Important conventions include:

- `m` denotes processing capacity;
- `u` denotes application potential;
- `rho` maps to $\rho_i$;
- `loss` maps to $\ell_i$;
- `tau_R` maps to $\tau_R$;
- `eta_xi` maps to $\eta_{\xi}$;
- `cost_xi` maps to $C_{\xi}$;
- `cost_kappa` maps to $C_{\kappa}$;
- `cost_psi` maps to $C_{\psi}$.

Experiment 6 exports both code names and manuscript symbols in `exp6_oat_tornado_data.csv`.

## 13. Reproducibility and validation

### 13.1 Seeds

Replication $r$ uses:

```text
master_seed + 1009 × r
```

Comparable scenarios use the same replication seeds.

### 13.2 Baseline consistency

All experiment scripts use the same baseline factory. The baseline audit can be run with:

```bash
python audit_baseline_consistency.py results_all_v3
```

### 13.3 Technical tests

The test suite checks state validity, probability bounds, allocation balance, incentive distribution, Theil-index input validity, and selected network operations.

### 13.4 Structural and parameter sensitivity

The repository includes topology, scale, role-composition, behavioral-coefficient, governance-cost, and value-function analyses.

### 13.5 External targets

The model contains no external empirical observations. The optional validation utility can compare simulation summaries with documented external targets supplied by the user.

## 14. Interpretation and limitations

The model uses synthetic agents and normalized parameters. Results are suitable for comparing conditional patterns and governance configurations. They should not be interpreted as point estimates for a real platform without calibration.

Role categories are analytical functions rather than exclusive institutional identities. A real organization may perform multiple roles.

The model abstracts from several features that may matter empirically, including domain-specific legal regimes, endogenous governance adoption, strategic misreporting, multi-layer networks, and detailed platform architecture.

## 15. GitHub release checklist

Before publishing the repository:

- add the final repository URL to the manuscript;
- select and add a software license;
- create a tagged release;
- archive the release in a persistent repository if required;
- add a `CITATION.cff` file after the author list and preferred citation are finalized;
- retain `requirements.txt` and the model version;
- include the aggregated outputs used for reported figures or provide a reproducible release artifact;
- document any empirical target file and its source;
- confirm that manuscript symbols, script names, and figure captions match the final article.
