# NeuralMemory

Persistent cognition and hybrid episodic memory on frozen Transformers (`Qwen3-1.7B` & `Qwen3-4B`).

## Repository Structure

```text
NeuralMemory/
├── ResearchHub/   Cross-model milestone summary, research memory, progress ledger & decisions
├── Qwen3-1.7B/    1.7B mechanism & architecture platform (1.7B-01 .. 1.7B-10, all AUDIT_OK)
└── Qwen3-4B/      4B baseline, controlled policy continuity & zero-training compression study
```

## Quick Entry Points

- **Architecture Milestone Overviews**:
  - Stage 1 (1.7B Mechanism & Hybrid Stack): [ResearchHub/MILESTONE_1_7B_ARCHITECTURE_SUMMARY.md](ResearchHub/MILESTONE_1_7B_ARCHITECTURE_SUMMARY.md)
  - Stage C1 (4B Full Stack, Astra Independent Review & Stage 2 Charter): [ResearchHub/MILESTONE_4B_STAGE_C1_AND_ASTRA_REVIEW.md](ResearchHub/MILESTONE_4B_STAGE_C1_AND_ASTRA_REVIEW.md)
- **Shared Research Progress**: [ResearchHub/RESEARCH_PROGRESS.md](ResearchHub/RESEARCH_PROGRESS.md)
- **Research Decisions Log**: [ResearchHub/RESEARCH_DECISIONS.md](ResearchHub/RESEARCH_DECISIONS.md)
- **1.7B Platform & Experiment Reports**: [Qwen3-1.7B/README.md](Qwen3-1.7B/README.md) · [Qwen3-1.7B/PROJECT_MEMORY.md](Qwen3-1.7B/PROJECT_MEMORY.md)
- **4B Baseline & History**: [Qwen3-4B/README.md](Qwen3-4B/README.md) · [Qwen3-4B/PROJECT_MEMORY.md](Qwen3-4B/PROJECT_MEMORY.md)

> Model weights (`model/`, `models/`), local run artifacts (`runs/`, `*.safetensors`), and Python environments (`.venv/`) are excluded from version control. Every experiment pairs a self-contained runner script with an independent read-only audit script (`AUDIT_OK`).
