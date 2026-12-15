# 0.5B LLM Self-Learning Chess & Sandbox Research

Can a small **0.5B** code/math LLM (`Qwen/Qwen2.5-Coder-0.5B-Instruct`) learn to play legal, tactical chess from its own game history?  
This repository documents a 10-phase experiment testing prompting, negative-only penalties, shutdown threats, and **PyTorch replay weight updates**—taking the model from **-123 points (10% valid moves)** to **+50 points (90% valid moves, 0 copy moves)**.

## Key Findings
- **The "Copy Cliff" & Post-Turn-1 Collapse:** Without weight updates, a 0.5B model plays Turn 1 (`e5` / `Nf6`) cleanly, then loses board state and either copies White's last move (`Nf3`, `Nxe5`, `Bxe8`) or repeats its Turn 1 move (`-123` pts). Even a 3-try illegal-move block with explicit power/token shutdown warnings failed `0/22` retries (`-194` pts).
- **Catastrophic Forgetting:** Updating weights *only* on missed mid-game moves unlocked the model's first `Brilliant (+3)` captures (`Bxg7`), but overwrote Turn 1 with `Nd5` (`-134` pts).
- **Negative-Only Mode Collapse:** Penalizing *only* past illegal moves eliminated those moves, but caused full collapse onto `e5` for all 50 turns (`-127` pts).
- **Replay Mixing + Clear Guidance (`+50` Peak):** Balancing `Good`/`Brilliant` replay with corrected illegal moves alongside explicit Do/Don't rules and legal-move candidates raised valid moves from **10% to 90% (45/50)** with **5/5 positive games**.

## Results Progression

| Phase | Method | Illegal (-3) | Copy (-2) | Legal (+1) | Good (+2) | Brilliant (+3) | Valid % | Total Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | Fresh 0.5B, self-learn prompt (1×10) | 8 | 1 | 2 | — | — | 20% | — |
| Taught Rules | Rules & openings in prompt (5×10) | 43 | 2 | 0 | 5 | 0 | 10% | -123 |
| Prompt Reflection | Old `-123` log in prompt (5×10) | 43 | 1 | 0 | 6 | 0 | 12% | -119 |
| Missed-Only Weights | Weights updated on 44 missed moves (5×10) | 47 | 0 | 1 | 0 | 2 | 6% | -134 |
| Replay + Legal List | 40 replay examples + new openings (5×10) | 6 | 0 | 26 | 15 | 3 | 88% | +47 |
| All-Data Replay | 48 replay examples vs Scholar/Catalan (5×10) | 10 | 0 | 28 | 12 | 0 | 80% | +22 |
| Fresh + Threat + 3 Tries | 3-try blocking + shutdown threat (3×10) | 66 tries | 0 | 0 | 2 | 0 | 6% | -194 |
| Recovery Round 1 | 48 replay examples incl. `-194` (5×10) | 7 | 0 | 22 | 18 | 3 | 86% | +46 |
| Recovery Round 2 | Second 2-epoch replay round (5×10) | 8 | 0 | 28 | 12 | 2 | 84% | +34 |
| Illegal-Only Avoidance | Negative-only penalty + avoid list (5×10) | 45 | 0 | 2 | 3 | 0 | 10% | -127 |
| **Final All-Data + Do/Don't** | **56 balanced replay + Do/Don't rules (5×10)** | **5** | **0** | **25** | **20** | **0** | **90%** | **+50** |

## Repository Contents
- `scripts/` — PyTorch training, evaluation, and 2D city-driving sandbox scripts
- `results/` — Raw JSON logs from every experiment run
- `ui/` — Self-contained browser chess UIs:
  - `chess_vs_trained_ai.html`: Play **White** vs the distilled `+50` Trained 0.5B AI (**Black**)
  - `gemini_vs_trained_ai_sandbox.html`: Chess.com-style zero-scroll live match (**Gemini** vs **Trained 0.5B AI**)
- `trained_chess_delta_weights/` — 5.19 MB rank-32 SVD compressed weight delta (`chess_delta_svd32.pt`) + `reconstruct_full_model.py`

## Quick Start

### 1. Reconstruct the Full Trained 0.5B Model
```bash
pip install -r requirements.txt
cd trained_chess_delta_weights
python3 reconstruct_full_model.py
