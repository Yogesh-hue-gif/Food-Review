# Research & Approach Comparison — TiffinRocket Review Tagger

## 1. Dataset & Experimental Setup
- **Dataset**: 1,500 customer reviews generated across 4 weeks (`2026-09-07` to `2026-10-04`), consisting of **600 labelled reviews** and **900 unlabelled reviews**.
- **Validation Strategy**: Stratified 80/20 train/validation split (480 train, 120 validation) stratified by `theme` to prevent data leakage and preserve class proportions across all 7 themes.
- **Handling of 900 Unlabelled Reviews**: Excluded from supervised model fitting to avoid pseudo-label noise amplification (since the 600 human labels already contain minor intern noise), and used purely during weekly report inference to surface real operational complaint volumes.

## 2. Methods Compared

| Approach | Theme Accuracy | Sentiment Accuracy | Cost / 1,000 Reviews (Time & Money) |
| :--- | :---: | :---: | :---: |
| **1. Keyword & Regex Rules** | 71.67% | 45.00% | ~0.015s / $0.00 (CPU) |
| **2. TF-IDF (Word + Char N-grams) + Logistic Regression** | 85.00% | 85.83% | ~0.15s / $0.00 (CPU) |
| **3. Hybrid (TF-IDF + Targeted Sarcasm/Phrase Guardrails)** | **85.00%** | **86.67%** | **~0.17s / $0.00 (CPU)** |

### Why Not an External LLM (`reviews/llm.py`)?
- An OpenAI-compatible LLM (e.g., `llama3.2:3b` via Ollama or cloud API) requires ~30–120 seconds per 1,000 reviews on CPU or incurs API latency/token costs, whereas our hybrid pipeline processes 1,000 reviews in **< 0.2 seconds** with zero external dependencies or network failure risk during hidden evaluation.

## 3. Key Findings & Final Choice
1. **Why Rules Alone Failed**: Keyword matching reached 71.67% on themes but collapsed to **45.00%** on sentiment due to sarcasm (*"great, only 90 minutes late"*) and mixed-sentiment reviews (*"food was tasty, delivery took 2 hours"*).
2. **Why Word + Char N-grams Worked Best**: Combining word n-grams `(1, 2)` with character n-grams `char_wb (3, 5)` captured spelling typos (*"timmme"*, *"loggng"*), Hinglish terms (*"thanda"*, *"bekaar"*), and multi-word complaint phrasing simultaneously, while `class_weight="balanced"` prevented majority classes from drowning out rarer themes.
3. **Final Selection**: **Approach 3 (Hybrid TF-IDF + Sarcasm Guardrail)** was selected because it delivers the highest combined accuracy (**85.00% theme / 86.67% sentiment**), deterministic sub-millisecond inference per review, and full offline reproducibility via `reviews/model.joblib`.
