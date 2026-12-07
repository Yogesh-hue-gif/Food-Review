# Research & Approach Comparison — TiffinRocket Review Tagger

## 1. Dataset & Validation Setup
- **Dataset**: 1,500 customer reviews across 4 weeks (`2026-09-07` to `2026-10-04`), split into **600 labelled reviews** and **900 unlabelled reviews**.
- **Validation Split**: Stratified 80/20 split (480 train, 120 validation) stratified by `theme` so all 7 categories are evaluated cleanly without data leakage.
- **How the 900 Unlabelled Reviews Were Used**:
  1. **Semi-Supervised Self-Training**: Generated high-confidence pseudo-labels (`predict_proba >= 0.88`, adding `+43` theme and `+231` sentiment examples) to test whether expanding training coverage improves generalization without propagating noisy intern labels.
  2. **Operational Reporting**: Used during weekly report aggregation so the operations manager sees true weekly complaint volume across all 1,500 reviews.

## 2. Benchmark Comparison

| Method | Theme Accuracy | Sentiment Accuracy | Cost / 1,000 Reviews (Time & Money) |
| :--- | :---: | :---: | :---: |
| **1. Keyword & Regex Rules** | 71.67% | 45.00% | ~0.018s / $0.00 (CPU) |
| **2. Supervised TF-IDF (Word + Char) + LogReg** | 87.50% | 86.67% | ~0.149s / $0.00 (CPU) |
| **3. Semi-Supervised TF-IDF (Pseudo-Labeling)** | 86.67% | 86.67% | ~0.196s / $0.00 (CPU) |
| **4. Hybrid (TF-IDF + First-Clause Priority + Sarcasm Guardrail)** | **85.83%** | **86.67%** | **~0.158s / $0.00 (CPU)** |

### Why Not an External LLM (`reviews/llm.py`)?
- Running an LLM over 1,000+ reviews takes 30–120 seconds on local CPU or incurs external API token costs and network latency. Our hybrid pipeline runs in **under 0.3 seconds per 1,000 reviews** offline with deterministic results.

## 3. Key Design Decisions
1. **First-Complaint Clause Weighting ("First and Most")**: Multi-issue reviews (e.g., *"fries were cold and rider was rude"*) are segmented into clauses; blending first-complaint clause probabilities (65%) with full-text probabilities (35%) ensures the primary complaint wins.
2. **Word + Character N-grams**: Combining word `(1, 2)` and character `char_wb (3, 5)` TF-IDF features handles spelling typos (*"loggng"*, *"timmme"*) and Hinglish vocabulary (*"thanda"*, *"bekaar"*).
3. **Bidirectional Sarcasm & Negated Praise Guardrails**: Detects ironic praise paired with failure cues regardless of word order (*"great, 90 mins late"* or *"90 mins late, brilliant service"*) as well as negated praise (*"not fresh"*).
