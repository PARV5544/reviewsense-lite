# ReviewSense Lite

**Lightweight Negation-Aware NLP & TF-IDF Sentiment Analysis for CPU-Only Customer Feedback Analytics**

> M.Tech Mini Project (CSE704 — Deep Learning) · Amity University Punjab, Mohali · Built for 8 GB RAM, CPU-only execution with **zero heavy runtime dependencies**.

---

## Architecture: Dual-Mode Five-Stage Pipeline

```mermaid
flowchart LR
    Input["1. Review Input<br/>Single Text / CSV Stream"] --> Norm["2. Text Normalizer<br/>Lowercase + Regex + Guard"]
    Norm --> Core["3. Sentiment Core<br/>2-Token Negation Gate + TF-IDF (1,2)-gram"]
    Core --> Gate["4. Decision Gate<br/>Pos >= +0.6 | Neu | Neg <= -0.6"]
    Gate --> View["5. Output View<br/>CLI / JSON / Web Dashboard"]
```

### Negation-Scope Polarity Inversion
Standard unigram bag-of-words models misclassify phrases like *"speaker volume is not good"* because `good` carries a positive weight. ReviewSense Lite applies a **2-token left lookback negation gate**:

$$S(r) = \sum_{i=1}^{n} \eta_i \cdot w(t_i), \quad \text{where } \eta_i = -0.8 \text{ if } \exists\, t_j \in \text{Negations } (i-2 \le j < i), \text{ else } +1.0$$

- **Positive:** $S(r) \ge +0.60$
- **Neutral:** $-0.60 < S(r) < +0.60$
- **Negative:** $S(r) \le -0.60$

---

## Verified Benchmark Results (10 Mobile Phone Reviews)

| ID | Review Snippet | Expected | Predicted | Score |
|---|---|---|---|---|
| R01 | Battery life is amazing and the OLED display is crisp and fast. | Positive | **Positive** | `+4.400` |
| R02 | Phone overheats quickly, camera is blurry, and battery drain is terrible. | Negative | **Negative** | `-6.900` |
| R03 | Delivered on time. Standard packaging, average sound quality. | Neutral | **Neutral** | `+0.000` |
| R04 | Not bad at all, performance is smooth and reliable for daily tasks. | Positive | **Positive** | `+3.900` |
| R05 | Superb build quality, fast charging, and worth every rupee. | Positive | **Positive** | `+4.500` |
| R06 | Worst purchase ever. Screen crashes and touch response is laggy. | Negative | **Negative** | `-5.700` |
| R07 | Camera is okay for daylight; battery lasts about one day. | Neutral | **Neutral** | `+0.000` |
| R08 | Build feels cheap and speaker volume is not good. | Negative | **Negative** | `-2.260` |
| R09 | Display brightness is impressive and software feels very clean. | Positive | **Positive** | `+2.600` |
| R10 | Defective charging port out of the box, completely disappointed. | Negative | **Negative** | `-3.900` |

### Architectural Footprint vs. Transformers
| Metric | Heavy BERT-Base (CPU) | ReviewSense Lite |
|---|---|---|
| **RAM Footprint** | ~420+ MB weights + runtime | **< 25 MB** (Pure Python stdlib) |
| **GPU Dependency** | Strongly Preferred | **None (CPU-Only)** |
| **10-Review Batch Latency** | ~350–900 ms (cold CPU) | **< 2 ms** |

---

## Quickstart

```bash
# Install in editable mode (zero required dependencies)
pip install -e .

# 1. Run the 10-review benchmark suite from the report
reviewsense-lite benchmark

# 2. Score a single product review with negation breakdown
reviewsense-lite predict "Build feels cheap and speaker volume is not good."

# 3. Stream-analyze a CSV collection (O(1) memory for large files)
reviewsense-lite batch --input data/sample_mobile_reviews.csv --column review

# 4. Launch the interactive Single + Batch CSV Web Dashboard
reviewsense-lite serve --port 8080
```

### Optional Hybrid TF-IDF + Logistic Regression Mode
For large labeled datasets (e.g., 10,000+ Amazon Mobile reviews), install the optional `[ml]` extra to enable `scikit-learn` TF-IDF `(1,2)`-gram + L2 Logistic Regression calibration alongside the pure-Python negation scorer:

```bash
pip install -e ".[ml]"
```

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```
