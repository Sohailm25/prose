Below is (1) a brief, **evidence‑checked research scan (as of Oct 15 2025)** focused on the four experiment ideas we scoped, (2) a **ranking** of which is the highest‑leverage/easiest, and (3) a **detailed, test‑driven PRD** that an engineer can execute end‑to‑end (including repo layout, tests, metrics, and acceptance criteria). I’ve grounded every factual claim with citations.

---

## 1) What the literature says (targeted scan, 2024–2025)

**The data & baseline (what you already have):**

* **ManyPeptidesMD**: 21,700 randomly sampled peptides (lengths 2–8) with 200 ns training trajs; validation/test trajs are 5 µs, OpenMM Amber14 with OBC1 implicit solvent at 310 K; subsampled evaluation sets and **TICA** projections are provided; a streaming **webdataset** of single frames exists to enable scale.
* **PROSE** (Transferable NF/TarFlow variant): a 280M‑param, all‑atom **invertible** flow trained on ManyPeptidesMD; **zero‑shot proposals** + **SNIS** deliver SOTA W2 metrics on unseen peptides up to 8 AA. PROSE finds **plain SNIS competitive with SMC** given a strong proposal; **scaled‑prior** (temperature scaling of the NF prior) helps inference‑time **temperature transfer**, but authors note **precise transfer to lower temperatures likely needs extra conditioning**. Code, weights, and data are open.
* **SBG** (Sequential Boltzmann Generators): TarFlow‑based invertible proposals in Cartesian coordinates + continuous‑time SMC (annealed Langevin transport) show strong peptide results and motivate more advanced inference beyond SNIS. Code pointer appears in the OpenReview entry.
* **TarFlow** (image‑scale NF that PROSE builds on): establishes that NFs can scale with Transformers and exact likelihoods; public repo available.

**Temperature transfer:**
Work on **temperature‑steerable flows** (TSF) shows conditioning a flow on **temperature** can produce a **family of densities** across T. Newer **Temperature‑Annealed BG** (2025) follows this internal‑coordinate path with spline‑based couplings. PROSE uses an **inference‑only scaled prior** and explicitly states that **low‑T accuracy likely requires additional conditioning**—a gap your Hypothesis A targets.

**AIS/SMC schedules:**
There’s a mature literature on **adaptive tempering** that picks β‑steps to maintain a desired **(conditional) effective sample size (CESS)**; **tempered SMC** and **annealed flow transport** methods report **large gains** from good schedules and transport kernels. SNIS vs SMC trade‑offs (variance reduction vs tuning cost) are documented; **NETS** and **Flow‑AIS Bootstrap (FAIS‑BO)** are recent references for learned transports/annealing. This strongly supports Hypothesis C (automated schedule search).

**Internal‑coordinate flows:**
Internal (bond lengths/angles/**dihedrals on tori**) are widely used for BGs; recent works develop **periodic coupling/spline flows** for torus variables, enabling invertible modeling of **φ/ψ** distributions. Temperature‑annealed BGs explicitly operate in internal coordinates. This supports feasibility of Hypothesis B but with nontrivial engineering (log‑Jacobian on manifolds, angle wrapping, chirality handling).

**Cross‑force‑field transfer:**
SNIS can reweight between **any** old/new target densities if you can evaluate the new energy; ManyPeptidesMD energies are Amber14/OBC1; **OpenMM** provides GPU energy evaluation for other FFs, but building **explicit‑solvent boxes** and ensuring stable energies is non‑trivial. PROSE reports center‑of‑mass (COM) **density correction** for non‑equivariant flows during reweighting (Eq. 12), which you’d need in any cross‑potential SNIS/SMC too.

---

## 2) Which experiment is highest‑leverage/easiest?

**Ranked by: novelty headroom → expected uplift per unit engineering → compute risk**

1. **C. Auto‑AIS/SMC schedule search (highest‑leverage + lowest risk).**
   *Why:* PROSE already shows SNIS ≈ SMC on unseen tetrapeptides; literature shows **adaptive tempering** (choose β to maintain target ESS/CESS) is principled and improves performance; you can implement this **without retraining** the sampler and test across ManyPeptidesMD’s **5 µs eval trajectories** at scale. Minimal new modeling—mostly **good engineering and evaluation**.

2. **A. Temperature‑conditioned PROSE (T‑PROSE).**
   *Why:* PROSE itself flags low‑T transfer as likely needing extra conditioning—clear, high‑value gap. Engineering is modest (add temperature embedding/adaptive layer norm; extend self‑refinement across T). Medium compute for fine‑tunes.

3. **B. Internal‑coordinate PROSE (iPROSE).**
   *Why:* Scientifically attractive, but heavier lifts (periodic flows, manifold log‑det, stable inverse to Cartesian for evaluation metrics) and more room for gotchas (chirality, bond constraints). Feasible—but bigger dev/test tax.

4. **D. Cross‑force‑field transfer (explicit solvent).**
   *Why:* High novelty, **highest engineering risk** (system prep, PBC, water models, cutoff schemes) and evaluation complexity. Great as a follow‑up if C/A go well.

**Recommendation:** Start with **C**. It’s the fastest credible path to a publishable result (concrete, measurable, and obviously useful to the community). Then **A**. Keep **B**/**D** as Phase 2.

---

## 3) Detailed PRD (engineering‑first, TDD‑oriented)

### Project title

**Prose-AIS: Schedule‑Optimized AIS/SMC for Transferable Normalizing‑Flow Proposals**

### Scientific hypotheses

H1. **Adaptive schedules** that target a fixed **CESS** per step **increase ESS per energy evaluation** and **reduce W2 distances** vs naive geometric or uniform β‑schedules for AIS/SMC when using PROSE proposals.
H2. **Schedule search** (e.g., CMA‑ES over a smooth parametric β(t)) yields **further gains** beyond local CESS‑adaptive schedules—particularly for **low‑T** and **multimodal** tetrapeptides/hexapeptides.
H3. Adding a light **move‑step** (Langevin/MALA) within SMC (as in SBG) **improves mode coverage at fixed compute** when paired with optimum schedules.

### Primary success metrics (identical to PROSE for comparability)

* **E‑W2**: Wasserstein‑2 between **energy** distributions (sensitive to fine‑grained structure).
* **T‑W2**: W2 on **dihedral‑torus** (periodic φ/ψ over residues).
* **TICA‑W2**: W2 on the first two **TICA** components (macrostate coverage).
* **ESS/N** (Kish) and **weight CV**.
  Definitions and computation match PROSE (POT for OT; Kish formula; torus metric). Acceptance is “**strictly better** than PROSE’s SNIS and non‑adaptive AIS baselines at equal energy‑eval budgets on held‑out tetrapeptides,” averaged across the official 30 systems.

### Datasets & targets

* **ManyPeptidesMD** eval data (5 µs per system; subsampled sets size 10k; TICA projections provided). Use tetrapeptides (30 systems) as primary benchmark; di- and octa‑peptides as secondary.
* **Energies** computed via the **provided OpenMM** setup for metric evaluation when required; all reweighting/targets use the same Amber14/OBC1 settings to stay apples‑to‑apples.
* **Proposals**: PROSE pretrained weights from the official repo.

### Baselines

1. **SNIS (no annealing)** with COM‑density correction (Eq. 12 in PROSE appendix).
2. **Discrete AIS** with **geometric β** schedule and **no move step**.
3. **Discrete AIS** with **CESS‑adaptive** schedule (target CESS ratio, standard tempered‑SMC heuristic).
4. **SBG‑style SMC** with simple annealed Langevin kernels, **geometric β**.

### Methods to implement (incremental; each with dedicated tests)

**M1. Weighting + COM correction.**
Implement **SNIS/AIS** log‑weights and **center‑of‑mass correction** for non‑equivariant flows exactly as in PROSE Eq. 12 (use mean atom‑count for the COM prior if required, per PROSE). Include **log‑weight clipping** at 0.2% highest weights, as used in PROSE.

**M2. CESS‑adaptive schedule (online).**
At intermediate β_k, choose next β_{k+1}>β_k to reach **CESS/N ≈ τ** (e.g., 0.5–0.8). Use standard ESS formula and numerical search (bisection) for β step; resample when CESS drops below τ. This is textbook tempered‑SMC.

**M3. Parametric schedule search (offline).**
Parameterize a **monotone β(t)** as a 4–8‑knot **cubic spline** or sigmoid mixture over t∈[0,1], enforce 0=β(0)<⋯<β(1)=1. Optimize parameters θ to **maximize ESS/N** (or minimize E‑W2/T‑W2) under a fixed energy‑eval budget using black‑box search (e.g., CMA‑ES). Start from geometric schedule; warm‑start CMA‑ES with the CESS‑adaptive schedule’s envelope.

**M4. Optional move‑steps.**
Add short **Langevin** (or MALA) steps at each stage (as in SBG): x ← x + η∇log π_β(x)+noise; accept/reject if using MALA. Keep step counts tiny to control energy calls; measure net benefit per energy eval.

**M5. Temperature target variants (bonus).**
At **higher T** targets, include PROSE’s **scaled prior** switch as a baseline. At **lower T**, schedule optimization should help; later, Hypothesis A (T‑conditioning) can be combined.

### Evaluation protocol

* Use the official **10k subsamples** and provided **TICA** projections for W2 metrics; POT for OT couplings. Compute **E‑W2**, **T‑W2**, **TICA‑W2** on **held‑out** tetrapeptides; report **means + 95% CI** across 30 systems.
* Report **ESS/N** and **weight CV** for all methods; log **energy‑eval counts** and wall‑time.
* For temperature transfer stress tests, reproduce PROSE’s **SAEL** experiment across T (if the auxiliary trajectories are available per paper); otherwise restrict to in‑distribution 310 K to avoid ungrounded claims.

### Acceptance criteria (Phase 1)

* On tetrapeptides at 310 K and fixed energy‑eval budget per sample set (same as PROSE tables), your **Auto‑AIS (M2/M3)** achieves **lower E‑W2 and TICA‑W2** than: (i) SNIS and (ii) geometric‑AIS baselines, with statistically significant improvement (paired t‑test across the 30 systems, p<0.05).
* **ESS/N** improves **≥20%** over geometric‑AIS at equal compute (the 20% threshold is a go/no‑go gate for shipping; it’s *not* claimed as a priori fact).

---

## 4) Repository plan (clear, batteries‑included)

**Repo name:** `prose-ais`
**License:** MIT for your original code; acknowledge PROSE/SBG/TarFlow third‑party snippets and their licenses per their NOTICE files.

```
prose-ais/
  README.md
  pyproject.toml
  requirements.txt
  LICENSE
  CONTRIBUTING.md
  Makefile

  configs/
    experiment/
      ais_geometric.yaml
      ais_adaptive.yaml
      ais_cmaes.yaml
      smc_langevin.yaml
    data/
      manypeptides.yaml
    eval/
      metrics.yaml
    logging/
      wandb_off.yaml

  src/
    data/
      loader_manypeptides.py
      tica_utils.py
    models/
      prose_wrapper.py        # wraps load/infer of PROSE weights
    energy/
      openmm_context.py       # Amber14/OBC1 at 310K from dataset card
    sampling/
      snis.py                 # weights + COM correction
      ais.py                  # geometric + CESS-adaptive schedules
      schedule_param.py       # spline/sigmoid parameterization, constraints
      cma_search.py
      moves.py                # Langevin/MALA kernels
    metrics/
      wasserstein.py          # POT-based W2; energy, torus, TICA
      ess.py                  # Kish ESS/N, CV
    runners/
      run_baselines.py
      run_ais.py
      run_smc.py
      eval_metrics.py
    utils/
      seeding.py
      logging.py
      io.py

  tests/
    unit/
      test_weights_com_correction.py
      test_ess_kish.py
      test_schedule_adaptive.py
      test_schedule_param_monotone.py
      test_w2_energy.py
      test_w2_torus.py
      test_tica_pipeline.py
    integration/
      test_snis_vs_ais_toy_doublewell.py
      test_ais_on_one_tetrapeptide.py
      test_smc_move_smallsteps.py
    e2e/
      test_full_benchmark_30_tetrapeptides.py  # marked slow

  scripts/
    download_data.py
    cache_tica.py
```

**Dependencies (pinned):** `pytorch` (for GPU infer), `POT` (W2), `numpy`, `scipy`, `deeptime` (TICA), `OpenMM` (metrics), `hydra-core`, `cma` (CMA‑ES), `wandb` (optional).

**Configuration:** Hydra configs under `configs/` for reproducible runs (dataset paths, seeds, budgets, schedule parameters).

**Reproducibility:**

* Fix seeds; use deterministic PyTorch where possible.
* Persist **proposal latent seeds**, **β schedules**, **log‑weights**, and **resampling indices** to enable perfect re‑runs.

---

## 5) Implementation details (with tests-first checkpoints)

### 5.1 Data & evaluation wiring

* **Loader** (`loader_manypeptides.py`): stream the **webdataset single frames** for proposal generation where needed; for metrics, use the **subsampled 10k** eval sets and **TICA** projections (paths and format per dataset card). Unit‑tests: verify counts, shapes, dtype; compare **exact** counts to the card (e.g., 30 tetrapeptides) and verify TICA dims.
* **Energy evaluation** (`openmm_context.py`): encapsulate Amber14/OBC1 at 310 K (exact snippet in the dataset card). Unit‑tests: compute energy of a known frame and assert deterministic equality across runs.
* **TICA** (`tica_utils.py`): if re‑computing, mirror lag time used to produce the provided projections; but by default **use provided TICA** to match PROSE evaluations. Unit‑test: confirm replay of projections equals provided arrays within tolerance.

### 5.2 PROSE proposal wrapper

* Load **official weights** and expose a `sample(n)` and `log_q(x)` API (the latter includes **COM density** if present in the model’s likelihood; documented in PROSE). Unit‑tests: reproducible samples for fixed seeds; `log_q` finite; shapes/dtypes.

### 5.3 Weighting and corrections

* **SNIS weights**: `w = exp(-β U(x)) / q(x)` with **COM correction** (divide out the COM radial density term in `log_q` per PROSE Eq. 12). Include **0.2% top‑weight clipping** before resampling. Unit‑tests: analytic checks on synthetic Gaussian + added radial term; verify that **COM correction lowers weight CV**.
* **ESS/N (Kish)**: implement `((∑w)^2)/(n∑w^2)/n`. Unit‑tests: match textbook examples.

### 5.4 Schedules

* **Geometric**: β_k = (k/K)^γ, default γ=1.
* **CESS‑adaptive**: Given particles at β_k with incremental log‑weights Δℓ(β), choose the next β_{k+1} by bisection so that CESS/N hits target τ (e.g., 0.6). Unit‑tests: on a toy target, CESS stays within ±0.02 of τ; schedule strictly increasing.
* **Parametric**: Monotone spline/sigmoid with constrained parameters; CMA‑ES objective = **−ESS/N** (or summed W2 metrics) under a fixed **energy‑eval budget**. Unit‑tests: monotonicity, end‑points β(0)=0, β(1)=1, constraints preserved after optimizer steps.

### 5.5 Move steps (optional)

* **Annealed Langevin**: one to three small steps per stage with tuned step size (`η`) under a budget; compute accept/reject if using MALA. Unit‑tests: on a Gaussian target, verify correct stationary mean/variance after many steps; in peptide toy (one tetrapeptide, tiny budget), verify **TICA‑W2** improves vs no‑move at same energy‑evals.

### 5.6 Metrics (POT; torus & TICA distances)

* **Energy W2**: cost c(i,j)=|E_i−E_j|².
* **Dihedral torus W2**: cost uses minimal signed angle difference on each φ/ψ component.
* **TICA W2**: Euclidean cost in provided 2D projections.
  Unit‑tests: deterministic W2 on synthetic distributions; angle‑wrapping tested at ±π boundaries.

### 5.7 Deterministic resampling and logging

* Use **systematic resampling** with fixed random streams; log **β schedule**, partial ESS, and per‑stage acceptance (if move‑steps).

---

## 6) Test plan (TDD, concrete)

**Unit tests (fast):**

1. `test_weights_com_correction.py`: synthetic COM‑biased proposal → SNIS with vs without correction; assert CV(w) decreases. (Matches PROSE Appendix D Eq. 12 rationale.)
2. `test_ess_kish.py`: matches Kish formula on known weight vectors.
3. `test_schedule_adaptive.py`: CESS stays near τ; β strictly increasing; stops at β=1.
4. `test_schedule_param_monotone.py`: spline monotonicity & endpoint constraints hold.
5. `test_w2_energy.py`, `test_w2_torus.py`: POT results stable; torus metric wraps properly.

**Integration tests (minutes):**

1. **Toy double‑well** (1D, with known ground truth): adaptive vs geometric schedules: verify **ESS/N** and **KL** improvement at same budget. (Methodological sanity test consistent with AIS literature.)
2. **One tetrapeptide** (from eval set): **Auto‑AIS** improves **TICA‑W2** and **ESS/N** vs geometric AIS at identical energy‑evals; log schedule and budget.

**End‑to‑end (slow, nightly/CI‑tagged):**

* **Full 30 tetrapeptides**: run baselines + Auto‑AIS; produce W2/ESS tables and CIs; archive artifacts (β schedules, weights, seeds).

---

## 7) Runbook

**Setup**

```bash
conda create -n prose-ais python=3.11 -y
conda activate prose-ais
pip install -r requirements.txt
make download_data   # uses HF dataset + cache
make fetch_prose     # download weights via huggingface per official repo
```

**Quick functional smoke tests**

```bash
pytest -q tests/unit
pytest -q tests/integration/test_ais_on_one_tetrapeptide.py -k "geometric or adaptive"
```

**Benchmark**

```bash
python -m src.runners.run_ais experiment=ais_adaptive \
    data.manypeptides.split=tetrapeptides eval.budget.energy_evals=... seed=...
python -m src.runners.eval_metrics
```

Artifacts: `results/<exp>/<system>/` with β schedule, ESS traces, W2 tables, and JSON summary.

---

## 8) Risk log and mitigations

* **Weight degeneracy at low T:** schedule may still collapse; enforce **tight τ** (higher CESS) and allow **more steps**; try **move‑steps** with tiny step sizes. Literature supports adaptive tempering as mitigation.
* **Compute drift:** lock **energy eval budgets**; log per‑stage calls; cap MALA steps; report W2 **per energy eval**.
* **Non‑equivariance artifacts:** ensure **COM correction** is always applied before reweighting/SMC.
* **Reproducibility:** persist seeds, schedules, resampling indices; CI runs **unit** tests for every PR, nightly runs **integration** set.

---

## 9) Paper outline (for when results land)

* **Title:** *Schedule‑Optimized Annealed Importance Sampling for Transferable Normalizing‑Flow Proposals in Molecular Ensembles*
* **Key figure:** ESS/N vs energy‑evals for 30 tetrapeptides; **W2 improvements** vs baselines; schedule visualizations.
* **Claims:** strictly empirical improvements under identical budgets; ablations (adaptive vs parametric vs moves).
* **Reproducibility:** link to repo, **HF dataset**, **OpenMM config**, and **exact β schedules** and seeds.

---

## 10) Brief plans for A/B/D (Phase‑2 PRDs)

### A) **Temperature‑Conditioned PROSE (T‑PROSE)**

**Hypothesis:** adding explicit **temperature conditioning** (embedding into adaptive layernorm/FiLM) improves **low‑T** sampling vs scaled‑prior alone. Implement: add T embedding; train **self‑refinement across {T_i}** (SNIS‑resampled batches) while freezing most layers. Outcomes: W2 at **low T** vs SP baseline. Risk manageable; aligns with **TSF**/**TA‑BG** prior art and PROSE limitation note.

### B) **Internal‑Coordinate PROSE (iPROSE)**

Implement torsion‑aware, **torus coupling layers** for φ/ψ; keep bond lengths/angles where appropriate; export to Cartesian for metric evaluation. Tests: invertibility on tori; chirality checks; compare with Cartesian PROSE at equal budgets. Engineering‑heavy but feasible; leans on existing **periodic flow** literature.

### D) **Cross‑Force‑Field Transfer (explicit solvent)**

SNIS reweight from PROSE proposal to **explicit‑water Amber** for selected tetrapeptides; careful **box building/PBC** in OpenMM; emphasize diagnostic plots of **weight CV** vs system size. (Do after C/A; highest setup risk.)

---

## 11) Why this is publishable (and where)

* **Method:** A principled, **engineered** improvement (adaptive schedules + parametric search) on top of **open samplers**; strong baselines; reproducible.
* **Novelty:** First systematic **schedule optimization study** for **invertible, transferable molecular samplers** at peptide scale (to our knowledge).
* **Venues:** ML systems (e.g., MLSys workshops), **AI4Science** venues, or molecular modeling/comp‑chem methods workshops.
* **Open assets:** code, configs, schedules, and seeds → community usefulness. PROSE authors explicitly encourage follow‑on work.

---

### Citations (selected)

* **ManyPeptidesMD dataset card** (splits, OpenMM config, formats).
* **PROSE paper (arXiv HTML)** — SNIS≈SMC observation, scaled‑prior for T transfer, limitations re: low T, COM correction Eq. 12, metric definitions.
* **SBG (ICML 2025)** — non‑equivariant invertible flows + continuous‑time SMC with annealed Langevin.
* **TarFlow** (Apple) and repo.
* **Adaptive/tempered SMC and AIS** (foundational + recent reviews).
* **Temperature‑Steerable Flows/TA‑BG** (conditioning across temperatures).
* **POT library** (Wasserstein). **OpenMM 7**.

---

### Final notes

* I’ve **avoided assumptions** beyond what the cited sources support and designed the study so it stands even if you **only** use the provided HF dataset and the **public PROSE weights**.
* If you want, I can generate **starter files** (README, Makefile, configs, and test stubs) matching the repo skeleton above—ready for a `git init`.

