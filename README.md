# NeuralMemory

**Persistent neural cognition and strictly bounded continuous memory on frozen Transformers (`Qwen/Qwen3-4B` & `Qwen/Qwen3-1.7B`).**

> **Core research question:** When raw conversation history and past KV caches are completely destroyed and the process restarts cold, can a strictly bounded external neural state allow a **bit-for-bit frozen** LLM to inherit experience, revise beliefs on new evidence, abstain when uninformed, and resist long-horizon noise — without unbounded cold-text RAG?

---

## Project Charter & Design Principles

Every experiment in this repository is governed by four hard constraints:

1. **Frozen Backbone, Separate Memory**: Base LLM weights (`Qwen/Qwen3-4B` and `Qwen/Qwen3-1.7B`, BF16) are never fine-tuned. Cognitive reasoning stays in the frozen Transformer; lightweight external modules supply experience-updated memory priors.
2. **True Cross-Process Causal Continuity**: Every evaluation physically discards raw history and old KV caches, persists only the memory state to disk, reloads it in an isolated OS process, and tests counterfactual controls (`zero_mem`, `state_reset`, `donor_swap`, `feedback_shuffle`) alongside exact hot-vs-cold equivalence (`max_abs = 0.0`).
3. **Strict $O(1)$ Bounded Convergence**: Online read/write latency must stay near-$O(1)$, and persistent memory footprint must converge to a strict upper bound as dialogue length $T \to \infty$. Full-context, thinking-enabled, and BM25/text-snapshot systems are used strictly as evaluation rulers — never hidden inside the main architecture.
4. **Auditability & Honest Negative Reporting**: Every experiment pairs a self-contained runner script with an independent read-only audit script (`AUDIT_OK`), zero-leakage split checks, AST anti-shortcut checks, 10,000-resample paired cluster bootstrap CIs, and full archival of failed runs and unresolved bottlenecks. All runs to date were executed locally on a single consumer **RTX 5060 Ti 16 GiB** (`0` cloud GPU credits spent).

---

## Two Research Tracks at a Glance

```mermaid
flowchart LR
    subgraph S1["Stage 1 & Route C · Multi-Slot Hybrid Stack (1.7B-01..15, 4B-59..62, 4B-64)"]
        direction TB
        X1["Dialogue Turn x_t"] --> SR["SlotRouter LoRA<br/>(Named Scene / Default Slot)"]
        SR --> NOTE["Explicit Working Note<br/>(<= 80 B CN / 240 B EN LoRA)"]
        SR --> MKV["Implicit 6-Layer memkv<br/>(6.0 MiB BF16 / slot)"]
        NOTE & MKV --> GATE["Dual-Signal Entropy-Guarded Gate<br/>(Lazy Read + ClarifyLoRA Loop)"]
        GATE --> BASE1["Frozen Qwen3-4B<br/>(LoRA unloaded at read)"]
    end

    subgraph S2["Stage 2 Route II · Span-Free Continuous Neural Experience Operator (4B-65 .. 4B-66a-v3)"]
        direction TB
        X2["Raw Input Tokens<br/>(Zero [M], Zero Spans)"] --> ENC["Causal Bilinear + Unary Scan<br/>Layers (embed, 0, 2, 4) + L14 Barrier"]
        ENC --> OP["ExperienceOperator66 (2.36M)<br/>L2Proto4 + 4-Abs / 4-Rel Dual-Timescale Delta"]
        OP <--> STATE[("Fixed 276.0 KiB BF16 State<br/>Shape (4, 8, 69, 64) · O(1) Forever")]
        STATE --> R2["Reader-v2 (Decoupled tau_release<br/>+ Causal Existence Trace z_t)"]
        R2 -->|"Single-Pass Injection<br/>L16 / L18 / L20, ClipRel <= 0.35"| BASE2["Frozen Qwen3-4B<br/>output = model(ids, mask, state)"]
    end

    S1 -->|"4B-63D: notes, summaries & thinking<br/>full-context collapse to chance on<br/>distributed experience calibration"| S2
```

### Track 1: Multi-Slot Hybrid Episodic Memory (`Stage 1` & `Route C`)

A frozen backbone paired with lightweight peripheral components: an explicit scene/period slot router (`SlotRouter`), ultra-compact rolling working notes (`<= 80 B` Chinese / `<= 240 B` English), slot-local 6-layer `memkv` matrices, an entropy-guarded dual-track read gate (`SafeSym-4B-Probe-Guard`), and a minimal-sufficient clarifier (`ClarifyLoRA-4B`).

| Milestone | Scope & Setup | Verified Headline Result | Report |
| --- | --- | --- | --- |
| **`1.7B-01..15` & `14b`** | Mechanism proof on frozen `Qwen3-1.7B`: `memkv` repro, 80B note writer, read gating, 3-path clarification loop, open-domain Chinese & English (`LongMemEval`) | Established dual-track complementarity, proved 1-slot linear `memkv` open-vocabulary resolution wall (`1.7B-12`), `SlotRouter v3.1` reached **100.0%** write routing on 16 suites (`10,184/10,184`) | [1.7B Architecture Summary](ResearchHub/MILESTONE_1_7B_ARCHITECTURE_SUMMARY.md) |
| **`4B-59..61b`** | Native migration to frozen `Qwen3-4B` on 16 GiB GPU (`0 OOM`): decoupled CN/EN writers, 6-layer `memkv-4B`, `Probe-Guard`, `ClarifyLoRA-4B` | 16 sealed benchmarks (`1,864` Q): **95.28%** (`95.15%` answerable, `89.1%` lazy-read `memkv` skip); 242-case blind 3-path clarification loop: **95.40% TAR**, **85.06% E2E**, **100% bystander retention** | [4B-61b Report](Qwen3-4B/experiments/2026-12-18_native_clarify_loop_61b.md) |
| **`4B-62`** | **Stage C1 Endgame**: Non-thinking `NeuralMemory-4B` vs **thinking-enabled** (`enable_thinking=True`) full-context `Qwen3-4B` across 4 arenas | 16 suites: **95.15%** vs **95.04%** (**20.5×** faster median read: `330 ms` vs `6.77 s`). 8.6K noisy stream: **`518 ms`** (**75.1×** faster than `38.91 s`) & constant `8.20 GiB` VRAM; exposed default-slot overflow (`0%`) and `S2` silent misbinding | [Stage C1 & Astra Review](ResearchHub/MILESTONE_4B_STAGE_C1_AND_ASTRA_REVIEW.md) |
| **`4B-63` & `4B-64`** | Stage 2 fork diagnostics (`63A–D`) & Route I zero-training fixes (`64`) | `63B` measured `memkv` write at **`35 ms/turn`** vs autoregressive note **`1,211 ms/turn`** (`34.6×` gap); **`63D`** showed notes, summaries, and even `67.7 s/Q` thinking full-context collapse to chance on distributed experience calibration. `4B-64` passed `10/12` engineering gates (`S5 4K/8K 0%→75%`, `S2 8K` pollution `0/12`, blind cross-slot `90.6%`, bounded global storage) | [4B-63](Qwen3-4B/experiments/2026-12-19_stage2_fork_diag_63.md) · [4B-64](Qwen3-4B/experiments/2026-12-21_stage2_route1_64.md) |

---

### Track 2: True Span-Free Single-Pass Continuous Neural Experience Operator (`Stage 2 Route II`, Active Frontier)

Motivated by `4B-63D`, Track 2 removes autoregressive text notes, `[M]` placeholder tokens, external candidate spans, and offline `top2`/`argsort` crutches completely. The target runtime contract is a pure single-pass forward interface:

```python
output = model(input_ids, attention_mask, experience_state)
```

- **State Footprint**: Strictly fixed **`276.0 KiB` (`282,624 B`)** BF16 tensor of shape `(4, 8, 69, 64)` — **0 bytes of growth** verified up to `1,024` sequential events.
- **Core Operator** ([`exp_operator_66.py`](Qwen3-4B/tools/exp_operator_66.py), `2.36M` params):
  - Multi-layer causal bilinear + unary content addressing over drift-resistant layers `("embed", 0, 2, 4)` gated by a learned `L14` neural boundary barrier (`5,162` params, learns punctuation/clause boundaries without explicit boundary labels).
  - Translation-invariant Euclidean prototype routing (`L2Proto4`, `R3_log_var` variance-aware matching) across 4 banks.
  - Sign-symmetric, magnitude-rectified **4-absolute + 4-relative dual-timescale Delta-Rule** update heads (preserving exact global sign symmetry and bounded equilibrium under long streams).
- **Single-Pass Reader** ([`exp_operator_66a_reader.py`](Qwen3-4B/tools/exp_operator_66a_reader.py) & [`exp_operator_66a_reader_v2.py`](Qwen3-4B/tools/exp_operator_66a_reader_v2.py)):
  - Strictly pre-L16 causal readout injected into frozen `Qwen3-4B` layers `(16, 18, 20)` under a unified relative perturbation cap `ClipRel <= 0.35`.
  - Exact mathematical invariants audited every run: `S = 0 ⇒ ΔH = 0.0` (bitwise identical to bare model), 12-tensor causal prefix invariance `= 0.0`, hot/cold reload diff `= 0.0`.
  - `Reader-v2` adds a decoupled release familiarity scale $\tau_{\text{release}}$ (solving the `G1` high-repetition variance-collapse paradox) and an unsigned causal in-prefill existence trace $z_t = \max(0.95 z_{t-1}, a_t)$.

#### Route II Progression (`4B-65` → `4B-66a-v3`)

| Round | Key Innovation / Diagnosis | Verified Outcome | Report |
| --- | --- | --- | --- |
| **`4B-65` → `65b`** | First local feasibility failed at `ln(2)/3` saddle (`65`), diagnosed 4 root causes; `65b` moved to early-mid layers with causal EMA rank-1 Delta operator | First OOD breakthrough (`M1/d8 93.8%`, `T1_sealed_63d 64.8%` beating all 5 `4B-63` baselines); audit exposed Bag-of-Values leakage and 6-gram shortcut | [4B-65](Qwen3-4B/experiments/2026-12-21_stage2_route2_65.md) · [4B-65b](Qwen3-4B/experiments/2026-12-21_stage2_route2_65b.md) |
| **`4B-65c` → `65e`** | Introduced `276 KiB` `L2Proto4` + `L14` neural boundary barrier + `L18 P-scalar-rbf` (`65c`), bounded `D-bind` + `ProjectorV3` (`65d`), mirror-bias fix (`65e`) | Crushed 256 KiB 6-gram (`85.3%` vs `56.2%`), vindicated Delta rule on `M4_drift` (`87.5%` vs `66.7%`, `p=6.1e-5`), passed `3/3` decoupled CF fidelity (`>=75%`); identified multiplicative ceiling of `[M]` wrapper and pivoted to true Span-Free | [4B-65c](Qwen3-4B/experiments/2026-12-24_stage2_route2_65c.md) · [4B-65d](Qwen3-4B/experiments/2026-12-24_stage2_route2_65d.md) · [4B-65e](Qwen3-4B/experiments/2026-12-24_stage2_route2_65e.md) |
| **`4B-66-gate0` → `66a-gates`** | Three pre-flight ablation gates: 0-byte `crow` familiarity, causal prefix check, shallow contextual drift catch (`-16.3 pp` → switched to `("embed",0,2,4)`), `4-abs+4-rel` heads | All `7/7` pre-flight gates PASS (`role_swap 100%` vs unary `0%`, `1..32` repeat + reversal `100%`, `1,024`-event stability PASS); locked `exp_operator_66.py` | [66-gate0](Qwen3-4B/experiments/2026-12-24_stage2_route2_66_gate0.md) · [66a-gates](Qwen3-4B/experiments/2026-12-24_stage2_route2_66a_gates.md) |
| **`4B-66a-full`** | First true Span-Free single-pass full benchmark (`sealed_v1`, 96 natural-Chinese worlds / 768 Q) | **84.40% Macro** (vs `full_off 83.51%`, `6-gram +32.81 pp`, zero-template human tests **89.06%**, idle trigger `0.78%`, `+40 ms` read overhead); code review exposed 5 subtle sampling/phase/soft-hard bugs | [4B-66a-full](Qwen3-4B/experiments/2026-12-24_stage2_route2_66a.md) |
| **`4B-66a-v2`** | Fixed 5 training/sampling bugs (zero edits to locked operator/reader) + brand-new orthogonal `sealed_v2` (`1,664` Q) | **`N1_role_swap = 92.50%`** (**`+45.00 pp`** over `full_off 47.50%`, `p=0.0000`), **`G4 (N3)` PASS**, unmarked-shock retention **87.50%**, `+6.38 pp` over `L18_only`; replay uncovered `G1` 32-repeat familiarity paradox & `N3` negative write-skip shortcut | [4B-66a-v2](Qwen3-4B/experiments/2026-12-25_stage2_route2_66a_v2.md) |
| **`4B-66a-v3`** *(Latest)* | Minimal `Reader-v2` ($\tau_{\text{release}}$ + causal existence trace $z_t$), matched `R0 vs R1` ablation, 5-split `sealed_v3` (`1,816` Q, 16-cluster `role_swap` + `N3_anti_shortcut`) | **Cured 32-repeat collapse** (`F_p50: 0.024→0.920`, `G1_rev4 81.25% PASS`), **`empty 100% / HardDecoy 100% / idle 0.00%`** (0/128 across all 3 exams), `C2` `+14.06 pp (p=0.0000)` over no-existence ablation, `sealed_v2_reg` rose across the board (`81.57%` Macro, `C1_rev 87.5%`), dual-timescale beat matched single-timescale `+9.90 pp (p=0.0028)` on `N3`, write `36.7 ms/turn`, read `+30.2 ms` | [4B-66a-v3](Qwen3-4B/experiments/2026-12-25_stage2_route2_66a_v3.md) |

#### Current Open Bottlenecks (Honest Status as of `4B-66a-v3`)

The Stage 2 Route II gate suite currently stands at **`1/8` (`G0 PASS`)**, so cloud scaling (`4B-66b`) remains **HOLD** until two cleanly isolated issues are resolved locally:

1. **Negative-Feedback Write-Recall Collapse Under Hard Commit**: Under the exact same `L_commit` training code, `single_timescale` achieves `80.8%` write recall on negative `N3` events (`77.1%` on `N3_anti_shortcut`), whereas the full dual-timescale model drops to `35.7%` (`31.3%` on `N3_anti_shortcut`) and leaves `5/16` `G1` entities unwritten over 32 repeats. This directly explains why `N3_anti_shortcut` (equal positive count, differing negative count) sits at `64.06%` vs 6-gram `84.38%`.
2. **Weak Existence Gain & Standard-Ranking Trade-Off in `Reader-v2`**: Learned `exist_eps` stalls near its `0.02` initialization (`~0.022`, decaying via `0.95^d` to `~0.005` relative norm at the answer token), leaving `39.1%` valid false abstains on unseen `sealed_v3` phrasings and a `-1.99 pp` Macro gap behind matched `R0_ReaderV1` (`81.34%` vs `79.35%`) on standard state ranking.

---

## Repository Structure

```text
NeuralMemory/
├── README.md                                  # Developer overview (this file)
├── AGENTS.md                                  # Workspace navigation & single-writer discipline
├── ResearchHub/                               # Cross-model synthesis & decision ledger (Chinese)
│   ├── MILESTONE_1_7B_ARCHITECTURE_SUMMARY.md # Stage 1 (1.7B) full architecture & signal-flow summary
│   ├── MILESTONE_4B_STAGE_C1_AND_ASTRA_REVIEW.md # Stage C1 (4B), independent review & Stage 2 Charter
│   ├── RESEARCH_PROGRESS.md                   # Complete chronological ledger (1.7B-01..15, 4B-01..66a-v3)
│   ├── RESEARCH_DECISIONS.md                  # Confirmed, tentative, and superseded architectural decisions
│   └── PROJECT_MEMORY.md                      # Shared hypotheses, evidence boundaries & active handoff
├── Qwen3-4B/                                  # Primary 4B engineering & Stage 2 Route II codebase
│   ├── tools/
│   │   ├── exp_operator_66.py                 # Locked 276 KiB Span-Free dual-timescale experience operator
│   │   ├── exp_operator_66a_reader.py         # Locked Reader-v1 (L16/18/20 single-pass injection)
│   │   ├── exp_operator_66a_reader_v2.py      # Reader-v2 (decoupled tau_release + causal existence trace)
│   │   ├── stage2_route2_66a_v3.py            # Latest 6-phase isolated runner (--cpu-only / --smoke / --full)
│   │   ├── audit_stage2_route2_66a_v3.py      # Independent read-only contract & result auditor
│   │   └── ...                                # Full history of runners, operators, and auditors (01..66a-v3)
│   ├── experiments/                           # Dated Markdown reports for every run (all AUDIT_OK logged)
│   ├── DEPLOYMENT.md                          # Local setup & pinned weight verification
│   └── requirements-windows.lock.txt          # Exact locked Python package versions
└── Qwen3-1.7B/                                # 1.7B mechanism & hybrid-stack platform (1.7B-01..15, 14b)
    ├── tools/                                 # Runners & read-only auditors for 1.7B-01..15 & 14b
    ├── upstream/write_clear_read/             # Reference memkv implementation used for controlled comparisons
    └── experiments/                           # Complete 1.7B experiment reports
```

> **Excluded from Git (`.gitignore`)**: Base model weights (`models/`, `model/`), large run artifacts and checkpoints (`runs/`, `*.safetensors`, `*.pt`), Python virtual environments (`.venv/`), and local caches/scratch folders (`.cache/`, `temp/`). Every script is self-contained and reproducible from the pinned Hugging Face base revisions below.

---

## Reproducing Locally

### 1. Hardware & Software Requirements

- **Tested GPU**: Single NVIDIA RTX 5060 Ti 16 GiB (all Stage 2 Route II runs peak at `8.0–10.5 GiB` VRAM with `0 OOM`).
- **Software Stack**: Python `3.12.5`, PyTorch `2.11.0+cu128`, Transformers `4.57.6`, Accelerate `1.12.0` (exact lockfile in [`Qwen3-4B/requirements-windows.lock.txt`](Qwen3-4B/requirements-windows.lock.txt)).
- **Pinned Base Weights** (official Hugging Face snapshots, Apache-2.0, frozen BF16):
  - `Qwen/Qwen3-4B` — revision `1cfa9a7208912126459214e8b04321603b3df60c`
  - `Qwen/Qwen3-1.7B` — revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`

### 2. Environment & Weight Setup

See [`Qwen3-4B/DEPLOYMENT.md`](Qwen3-4B/DEPLOYMENT.md) and [`Qwen3-1.7B/README.md`](Qwen3-1.7B/README.md) for step-by-step setup. In short (PowerShell on Windows; equivalent `python3 -m venv` works on Linux):

```powershell
cd Qwen3-4B
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock.txt

# Download & SHA-256 verify pinned Qwen/Qwen3-4B weights locally into Qwen3-4B/models/Qwen3-4B
.\.venv\Scripts\python.exe -B .\tools\download_qwen3.py
```

### 3. Running & Auditing the Latest Span-Free Operator (`4B-66a-v3`)

Every Stage 2 Route II script follows a strict three-tier verification workflow (`--cpu-only` contract check → `--smoke` end-to-end GPU check → `--full` multi-PID isolated run) followed by an independent read-only audit:

```powershell
cd Qwen3-4B

# 1. Fast CPU mathematical contract & leakage audit (~25 s, no GPU required)
.\.venv\Scripts\python.exe -B .\tools\audit_stage2_route2_66a_v3.py --cpu-only

# 2. Fast GPU smoke test across all 6 isolated phases
.\.venv\Scripts\python.exe -B .\tools\stage2_route2_66a_v3.py --smoke
.\.venv\Scripts\python.exe -B .\tools\audit_stage2_route2_66a_v3.py --run-dir .\experiments\runs\4B-66a-v3-smoke --smoke

# 3. Full 6-phase isolated run (~57 min on RTX 5060 Ti, peak ~8.9 GiB VRAM) + read-only audit
.\.venv\Scripts\python.exe -B .\tools\stage2_route2_66a_v3.py --full
.\.venv\Scripts\python.exe -B .\tools\audit_stage2_route2_66a_v3.py --run-dir .\experiments\runs\4B-66a-v3
```

A valid run prints `AUDIT_OK 4B-66a-v3 ... violations=0 hot_cold=19/19 max_abs=0.0 zero_vs_bare=0.0 s0_delta=0.0 prefix_12=0.0 noop=0.0`.

---

## Documentation Guide (Chinese Research Archive)

The codebase and scripts use English identifiers, while the in-depth experiment reports, forensic failure analyses, and architectural design reviews are maintained in Chinese:

- **Start here (High-Level Syntheses)**:
  - [Stage 1 · 1.7B 架构总论与信号链路](ResearchHub/MILESTONE_1_7B_ARCHITECTURE_SUMMARY.md)
  - [Stage C1 · 4B 全栈收官、独立复核与 Stage 2 宪章](ResearchHub/MILESTONE_4B_STAGE_C1_AND_ASTRA_REVIEW.md)
- **Full Research Ledgers**:
  - [跨模型研究进展总表 (`RESEARCH_PROGRESS.md`)](ResearchHub/RESEARCH_PROGRESS.md)
  - [研究决策与反证记录 (`RESEARCH_DECISIONS.md`)](ResearchHub/RESEARCH_DECISIONS.md)
  - [4B 实验日志 (`RESEARCH_LOG.md`)](Qwen3-4B/experiments/RESEARCH_LOG.md) · [4B 项目记忆 (`PROJECT_MEMORY.md`)](Qwen3-4B/PROJECT_MEMORY.md)

---

## Acknowledgments, License & Citation

- Frozen foundation backbones: [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0).
- Reference single-state `memkv` baseline adapted for controlled comparisons in `Qwen3-1.7B/upstream/`: [xiaol/Multi-state-RWKV-online-memory](https://github.com/xiaol/Multi-state-RWKV-online-memory) (pinned commit `fdfbf2164068df0ff34f8c1b5a431cbc10105628`).
- **License**: Released under the [Apache License 2.0](LICENSE).
- **Citation**: Citation metadata is provided in [CITATION.cff](CITATION.cff) (or via GitHub's *Cite this repository* panel).
