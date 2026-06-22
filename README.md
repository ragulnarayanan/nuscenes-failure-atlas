# nuScenes Failure Atlas

**A data-centric study of where and why a 3D object detector fails on real driving data.**

Evaluated a strong nuScenes detection baseline (megvii) on the full validation split (6,019 samples, 187,528 ground-truth objects), matched predictions to ground truth, and built a model that predicts detector misses from object metadata alone — then localized 76% of all failures to a single, addressable slice.

---

## Headline Results

- **Overall recall: 71.3%** on 187,528 val objects (center-distance matching, 2m).
- **Miss-prediction model: 0.94 ROC-AUC** — detector failure is highly predictable from metadata (distance, LiDAR points, visibility, class).
- **76% of all misses** are concentrated in one slice: objects beyond 30m with fewer than 5 LiDAR points (38% of objects, 43% recall).
- **Failure is driven by sensing geometry, not class:** distance (0.57) + point count (0.29) = 86% of feature importance.
- **Statistically validated:** failure-mode differences confirmed with bootstrap 95% confidence intervals and two-proportion z-tests (all p<0.001) — effects are significant, not sampling noise.

---

## The Three Failure Axes

**1. Distance** — recall collapses with range

![Recall by distance](results/recall_by_distance.png)

| Distance | Recall |
|----------|--------|
| 0-10m | 97.7% |
| 10-20m | 93.7% |
| 20-30m | 88.8% |
| 30-40m | 80.1% |
| 40m+ | 35.0% |

**2. LiDAR point density** — recall tracks how well an object is sensed

![Recall by point density](results/recall_by_points.png)

| Points | Recall |
|--------|--------|
| 0 | 32.0% |
| 1-5 | 68.5% |
| 6-20 | 86.8% |
| 21-100 | 94.1% |
| 100+ | 98.2% |

**3. Visibility (occlusion)** — independent of distance

![Recall by visibility](results/recall_by_visibility.png)

| Visible | Recall |
|---------|--------|
| 0-40% | 53.1% |
| 40-60% | 66.1% |
| 60-80% | 72.6% |
| 80-100% | 82.5% |

---

## Statistical Validation

Recall metrics are reported with uncertainty, not just point estimates:

- **Bootstrap 95% confidence intervals** (1,000 resamples per slice) — with 187K objects the intervals are tight (~0.3% wide) and non-overlapping across distance bins, so each bin's recall is distinguishable from the next.
- **Two-proportion z-tests** confirm the failure-mode differences are statistically significant: the 40m+ recall drop (80.1% → 35.0%) gives z=132, p<0.001; even the small near-field drop (0-10m vs 10-20m) is significant at p<0.001.

![Recall by distance with confidence intervals](results/recall_ci.png)

The takeaway: the distance-driven failure pattern is a real, significant effect — not an artifact of sampling.

## Key Insight — the class paradox

Per-class recall looked backwards at first: large objects (construction_vehicle 32%, trailer 45%, truck 55%) scored WORSE than small ones (traffic_cone 83%, pedestrian 79%). But feature importance shows class identity barely matters (~0.01 each) once distance and point count are controlled for. The apparent class effect is mostly a distance artifact — rarer/larger vehicles are annotated farther out. Detector failure is fundamentally about sensing conditions, not object type.

![Recall by class](results/recall_by_class.png)

![Feature importance](results/feature_importance.png)

---

## Stage 6 — Diagnosis as Deliverable

Rather than claim a model improvement without a training pipeline, the actionable output is a **failure localization**:

> 76% of all detector misses occur in objects beyond 30m with <5 LiDAR points. This slice is 38% of objects but accounts for three-quarters of failures, at only 43% recall.

**Recommendation:** data and sensing effort targeting this regime yields the highest return —
- multi-sweep point accumulation to densify far/sparse objects,
- targeted labeling/mining of the 30m+ sparse regime,
- per-range evaluation gating so far-field regressions are caught.

A general "better model" is the wrong lever; the failure is concentrated and addressable.

---

## Method

1. Load nuScenes val GT (metadata only — no sensor blobs needed for this analysis).
2. Load megvii detection predictions (official nuScenes-hosted baseline).
3. Match per sample, per class, by center distance (2m) → label every GT object detected/missed.
4. Slice recall by distance, point density, visibility, class.
5. Train RandomForest to predict misses from metadata → 0.94 ROC-AUC + feature importance.
6. Localize failure mass → 76% in one slice → data-centric recommendation.
7. Validate statistically → bootstrap confidence intervals + two-proportion z-tests on every failure-mode claim.

## Stack
nuScenes-devkit · pandas · numpy · scikit-learn · matplotlib · Google Colab

## Honesty notes
- "megvii" is a published detection baseline; predictions are the official released results. I evaluated and analyzed them — I did not train the detector.
- Recall uses center-distance matching (nuScenes convention), 2m threshold, per class.
- The Stage 6 recommendation is a diagnosis-driven prioritization, not a measured model improvement.

## Artifacts
All in [`results/`](results/):
- [`recall_by_distance.png`](results/recall_by_distance.png) — recall vs range
- [`recall_by_points.png`](results/recall_by_points.png) — recall vs LiDAR density
- [`recall_by_class.png`](results/recall_by_class.png) — per-class recall
- [`recall_by_visibility.png`](results/recall_by_visibility.png) — recall vs occlusion
- [`recall_ci.png`](results/recall_ci.png) — recall with 95% bootstrap confidence intervals
- [`feature_importance.png`](results/feature_importance.png) — what predicts a miss
- [`gt_matched.csv`](results/gt_matched.csv) — 187K objects, per-object hit/miss + metadata

Notebooks: [`notebooks/`](notebooks/) — matching/analysis + statistical validation

## Author
Ragul Narayanan Magesh — github.com/ragulnarayanan
