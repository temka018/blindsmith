# Privacy Analysis of the Blindsmith Oracle

## 1. Threat Model

Let $\mathcal{R}$ be the domain of structured entity bundles (e.g., all rows belonging to one customer, principal, or account). A private dataset is $D = (r_1, \dots, r_n) \in \mathcal{R}^n$.

We consider two standard neighborhood relations:
- **Add/Remove ($D \sim_{\text{add}} D'$):** $|D \triangle D'| = 1$.
- **Replacement ($D \sim_{\text{rep}} D'$):** $|D| = |D'| = n$ and $D, D'$ differ at a single index $i^*$.

An untrusted, adaptive, randomized synthesizer $\mathcal{A}$ interacts with the local oracle across rounds $t = 1, 2, \dots, R$. Conditioned on prior oracle outputs $\tau_{<t}$, $\mathcal{A}$ chooses an arbitrary Python program string $P_t$. No honesty or termination assumptions are made on $P_t$.

## 2. Sensitivity Bound (Per-Entity Isolation)

**Lemma 1.** For every candidate $P_t$ accepted by static AST checks, per-entity evaluation defines a deterministic total mapping
$$g_{P_t} : \mathcal{R} \to \{\text{OK}\} \cup \Sigma(P_t, V_{\text{pub}})$$
where $\Sigma(P_t, V_{\text{pub}})$ is constructed statically from $(P_t, V_{\text{pub}})$ prior to reading $D$, with $|\Sigma(P_t, V_{\text{pub}})| \le M_{\max}$. Consequently:
1. Total failure count $F(D) = \sum_{r \in D} \mathbb{I}[g_{P_t}(r) \neq \text{OK}]$ satisfies $|F(D) - F(D')| \le 1$ under both $\sim_{\text{add}}$ and $\sim_{\text{rep}}$.
2. Histogram $c(D) = (c_s(D))_{s \in \Sigma}$, $c_s(D) = \sum_{r \in D} \mathbb{I}[g_{P_t}(r) = s]$, is monotonic with $\|c(D) - c(D')\|_1 \le 1$ under $\sim_{\text{add}}$ and satisfies $\|c(D) - c(D')\|_1 \le 2$ under $\sim_{\text{rep}}$.

*Proof.* Static AST validation rejects imports, globals, nonlocals, classes, try blocks, mutable defaults, attribute writes, and leading-underscore identifiers. In hardened mode (`ProcessWorker`), the worker parent is spawned without $D$ in its address space; each entity $r_i$ is evaluated in a disposable `os.fork()` child with closed IPC pipes, `RLIMIT_NOFILE = (0, 0)`, CPU/recursion caps, and a wall-clock `SIGKILL` timeout. Exception message strings and return values are discarded inside the worker, which emits a single index in $\{0, \dots, |\Sigma|\}$ before calling `os._exit(0)`. Thus $g_{P_t}(r_i)$ cannot depend on $r_j$ ($j \neq i$). Adding, removing, or replacing one entity changes $F(D)$ by at most $1$ and shifts at most one bucket (add/remove) or two buckets by $\pm 1$ (replacement). $\square$

## 3. Exact Rational Mechanisms

**Lemma 2.** Over exact rationals (`fractions.Fraction`) and uniform integer draws (`secrets.randbelow`), without IEEE-754 floating-point arithmetic:
1. `bernoulli_exp`($\gamma$) returns $1$ with exact probability $e^{-\gamma}$ for $\gamma \in \mathbb{Q}_{\ge 0}$ via Von Neumann's alternating factorial series:
   $$\Pr[K \text{ odd}] = \sum_{m=0}^\infty \left(\frac{\gamma^{2m}}{(2m)!} - \frac{\gamma^{2m+1}}{(2m+1)!}\right) = e^{-\gamma}.$$
2. `discrete_laplace`($\varepsilon_{\text{gate}}$) adds integer noise $Z$ with $\Pr[Z = z] = \frac{e^{\varepsilon_{\text{gate}}} - 1}{e^{\varepsilon_{\text{gate}}} + 1} e^{-\varepsilon_{\text{gate}}|z|}$, making threshold indicator $b_t = \mathbb{I}[F(D) + Z \ge \tau]$ exact $(\varepsilon_{\text{gate}}, 0)$-DP.
3. `exponential_mechanism` proposes uniformly over $\Sigma$ and accepts $s$ with probability `bernoulli_exp`$\bigl(\lambda(u_{\max} - c_s(D))\bigr)$, where $\lambda = \varepsilon_{\text{select}}$ ($\sim_{\text{add}}$) or $\varepsilon_{\text{select}} / 2$ ($\sim_{\text{rep}}$). Conditional on acceptance, $\Pr[\hat{S} = s] = \frac{e^{\lambda c_s(D)}}{\sum_j e^{\lambda c_j(D)}}$, which satisfies exact $(\varepsilon_{\text{select}}, 0)$-DP.

## 4. Zero-Cost Counterexample Synthesis

**Lemma 3.** Both baseline pre-shield checks (`preshield`) and post-selection witness search (`search_signature` + delta-debugging minimization) operate exclusively on $(P_t, V_{\text{pub}}, \mathcal{S}_{\text{pub}}, \hat{s}_t)$ and independent local randomness. By post-processing immunity of Differential Privacy, witness synthesis incurs $\varepsilon = 0$ additional privacy loss. If $P_t$ encodes an uninvertible trapdoor predicate (e.g. targeting a specific secret value), public search returns `None` without accessing $D$.

## 5. Adaptive Composition Under a Pay-as-You-Go Filter

**Theorem 1.** Let `PrivateOracle` run with budget cap $\varepsilon_{\max} \in \mathbb{Q}_{\ge 0}$. Against any adaptive randomized adversary $\mathcal{A}$, the complete interaction transcript $\mathcal{T}(D)$ satisfies $(\varepsilon_{\max}, 0)$-Differential Privacy:
$$\forall D \sim D', \forall E: \quad \Pr[\mathcal{T}(D) \in E] \le e^{\varepsilon_{\max}} \Pr[\mathcal{T}(D') \in E].$$

*Proof.* Conditioning on $\mathcal{A}$'s internal coins $r_{\mathcal{A}}$, at every sub-step $j$ the mechanism $\mathcal{M}_j$, its cost $\varepsilon_j \in \{0, \varepsilon_{\text{gate}}, \varepsilon_{\text{select}}\}$, and the stopping condition $\sum_{i=1}^j \varepsilon_i \le \varepsilon_{\max}$ are fixed functions of the public prefix $o_{<j}$ and $r_{\mathcal{A}}$, deducted before reading $D$ (Rogers et al., NeurIPS 2016, Theorem 3.1). By chain rule:
$$\frac{\Pr[\mathcal{T}(D) = \tau \mid r_{\mathcal{A}}]}{\Pr[\mathcal{T}(D') = \tau \mid r_{\mathcal{A}}]} = \prod_{j=1}^K \frac{\Pr[\mathcal{M}_j(D \mid o_{<j}, r_{\mathcal{A}}) = o_j]}{\Pr[\mathcal{M}_j(D' \mid o_{<j}, r_{\mathcal{A}}) = o_j]} \le \exp\left(\sum_{j=1}^K \varepsilon_j\right) \le e^{\varepsilon_{\max}}.$$
Summing over $\tau \in E$ and averaging over $r_{\mathcal{A}}$ completes the proof. When `metronome_sec` is set so execution and synthesis finish prior to the deadline, response emission is padded to a fixed wall-clock interval independent of $D$. $\square$
