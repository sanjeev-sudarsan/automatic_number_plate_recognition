# ANPR Technical Report (Submission)

## 1) Scope and objective
This project implements an end-to-end ANPR pipeline for Indian highway scenarios across SLFF and MLFF constraints:
- Vehicle detection
- License plate localization
- License plate OCR

The implementation emphasizes reproducibility, modular code structure, and edge-aware design choices for deployment on NVIDIA Orin NX (16GB).

## 1.1) Hardware used for training and evaluation
All experiments and artifact generation in this submission were run from the provided development environment (Ubuntu containerized workspace) on the following host hardware:

| Component | Available hardware |
|---|---|
| CPU | Intel Core i5-7200U @ 2.50GHz (2 physical cores / 4 threads) |
| System RAM | 7.7 GiB |
| Swap | 2.0 GiB |
| GPU | NVIDIA GeForce 940MX |
| GPU VRAM | 4096 MiB |
| NVIDIA Driver | 582.28 |
| CUDA runtime | CUDA 13.0 |

Practical implication:
- This is a constrained development setup (especially GPU generation and memory), so training and evaluation choices were optimized for feasibility and reproducibility within project timelines rather than maximum scale.

## 2) Data and preparation summary
For training an end-to-end ANPR pipeline, we need data coverage across three supervision targets:
- Vehicle detection labels
- License plate localization labels
- OCR text labels

We evaluated multiple options as listed below

### Dataset sources and comparison
| Dataset | Source | Access type | Labels relevant to ANPR | Notes |
|---|---|---|---|---|
| Indian Vehicle Dataset (OCR + plate data used in this project) | https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset/data | Free / public Kaggle dataset | Plate localization and OCR text annotations (used via `plate_detection_ocr` split in this repo) | Strong fit for OCR and plate-specific training/evaluation. |
| UVH-26 | https://huggingface.co/datasets/iisc-aim/UVH-26 | Free / public dataset | Vehicle detection annotations | Good fit for vehicle-stage detector baseline and parser compatibility. |
| VisionPlateANPR (reference option) | https://ieee-dataport.org/documents/visionplateanpr-indian-vehicle-classification-license-plate-detection-and-ocr-dataset | Paid (IEEE DataPort) | Vehicle classification + plate detection + OCR-oriented labels | Broad coverage but paid access; not used in this project run. |
| CCPD-family datasets (reference option) | Common public mirrors (China plate datasets) | Generally free/public | Plate detection + OCR-oriented labels | Large scale, but domain/plate-format mismatch for Indian registration patterns in this iteration. |
| UFPR-ALPR / AOLP-style datasets (reference option) | Public academic benchmark hosts | Generally free/public | Plate detection + OCR labels | Useful benchmarks, but integration/normalization overhead vs project timeline. |
| Additional Indian road image collections (reference option) | Mixed public/community sources | Mixed (free/public varies by source) | Typically partial labels (often detection-only or OCR-only) | Considered for diversity, but label consistency and consolidation cost was high for this timeline. |

Key decision:
- No single free dataset we could reliably access in this project timeline had all required labels and image coverage across vehicle detection, plate localization, and OCR in one place.
- Therefore, we trained and evaluated using different datasets per stage (vehicle detector from UVH-26, plate/OCR from Indian Vehicle Dataset components).

### Selected dataset A: UVH-26 (vehicle detection)
Dataset used:
- UVH-26 validation split (`UVH-26-Val`), COCO format, parsed through the project data layer.

Supported classes (as used in this project):
- Multi-class vehicle categories in UVH-26 EDA include:
	`Two-wheeler`, `Three-wheeler`, `Hatchback`, `LCV`, `Sedan`, `SUV`,
	`Truck`, `Bus`, `MUV`, `Bicycle`, `Van`, `Tempo-traveller`, `Mini-bus`, `Others`.

Why this dataset was chosen:
1. Format compatibility and integration speed
- COCO-style annotations fit directly into the parser/export flow.
- Reduced schema-mapping effort under project timeline constraints.

2. Coverage for project objectives
- Provides strong baseline supervision for the vehicle-detection stage.
- Enough diversity for establishing first-pass detector metrics and bottleneck analysis.

3. Time-to-first-result
- Enabled rapid baseline training and evaluation while preserving time for report quality and failure analysis.

Why only UVH-26 validation split was used:
- Compute and schedule constraints: all stages (EDA + detector + OCR + evaluation + report) had to be completed within the project window.
- Objective in this iteration was reproducible end-to-end execution first, then expansion.
- Validation-only was sufficient to expose main failure trends and guide next-step priorities.

### Selected dataset B: Indian Vehicle Dataset component (`plate_detection_ocr`)
Dataset used:
- `plate_detection_ocr` subset (VOC XML), parsed into unified records for plate and OCR workflows.

Supported classes/labels:
- License plate bounding boxes (plate localization target).
- OCR text labels (alphanumeric plate strings).
- Derived line-type grouping (`1-line` / `2-line`) used for evaluation breakdown.

Why this dataset was chosen:
1. Direct OCR/plate supervision
- Provides both plate regions and corresponding text labels needed by OCR training/evaluation.

2. Practical integration
- Existing parser path for VOC-style annotations reduced onboarding friction.
- Compatible with crop-based OCR dataset export and evaluation CSV generation.

3. Project fit
- Supports required analysis of line-type sensitivity and plate-text failure patterns.

### Preparation flow and design choices
- Detector training data exported via `anpr-prepare-data` into `training_data/`.
- OCR training/eval samples derived from parsed plate crops and exported through OCR data prep utilities.
- Plate config tuned against observed label lengths/charset in prepared OCR data.

### Why this preparation approach (instead of full standardization first)
In production programs, datasets are typically standardized into a canonical schema before model import. For this project, we chose parser-first normalization because:
- It minimized upfront migration time and preserved momentum toward full deliverables.
- It allowed targeted corrections (plate charset/length tuning) exactly where needed by the OCR trainer.
- It kept the code path transparent and testable for interview walkthrough.

### Why FiftyOne was not the primary runtime path
FiftyOne was kept as an optional long-term dataset inspection and curation layer, not as the mandatory pipeline runtime path, because:
- It adds operational complexity for mandatory project execution.
- The required metrics/report artifacts can be generated with deterministic CLI + parser workflows.
- For short timelines, a lightweight reproducible path is easier to validate end-to-end.

FiftyOne remains valuable for future iterations (interactive failure mining, label QA, curation loops).

## 3) Model pipeline
This implementation uses a practical two-stage stack: YOLOv8 for detection and fast-plate-ocr for text recognition. The primary goal was to deliver a complete, reproducible ANPR pipeline within project constraints while keeping the path to edge deployment realistic.

### Detection model (YOLOv8)
- Vehicle detector fine-tune output: local training artifacts (summarized in this report via copied figures).
- Plate detector fine-tune output: local training artifacts (summarized in this report via copied figures).

Why this choice worked well for this project:
- The core training/evaluation infrastructure came from Ultralytics, and we implemented project-level wrappers around it for reproducible dataset prep, run orchestration, and artifact collection.
- YOLO pretrained checkpoints were already trained on multiple vehicle-relevant classes, which made transfer learning easier and reduced the amount of task-specific fine-tuning needed.
- The model family has a proven speed/accuracy balance for edge-oriented scenarios and a mature optimization/export ecosystem.
- YOLO deployments are already commonly quantized in practice (FP16/INT8), which aligns with the Orin NX deployment path.

### OCR model (fast-plate-ocr)
- OCR fine-tune + runtime spec output: local model spec artifact used by the OCR runtime integration.
- Inference runtime integration: `models/fast_plate_ocr_model.py`
- Evaluation output schema: `gt_text,pred_text,line_type` under `artifacts/eval/`

Why this choice worked well for this project:
- OCR training and evaluation infrastructure was already available, so we could reuse existing components rather than building a custom OCR stack end-to-end.
- A pretrained starting point was available, enabling fine-tuning for task adaptation rather than heavy from-scratch training.
- The model is purpose-built for plate recognition and integrates directly with our crop-based OCR evaluation flow.
- The approach is compatible with practical quantization/optimization workflows used in production edge inference.

### Training setup and hyperparameters
This project uses transfer learning/fine-tuning rather than from-scratch training, with run configurations captured in:
- detector run argument exports (`args.yaml`) from local training jobs
- `configs/ocr_training.yaml`

Detector training summary:
| Model | Epochs completed (best) | Batch size | Image size | Optimizer | Validation split | Notes |
|---|---:|---:|---:|---|---:|---|
| Vehicle detector (YOLOv8) | 20 (20) | 16 | 640x640 | AdamW | 0.20 | Fine-tuned from pretrained YOLO checkpoint; split from prepared YOLO `train/val` folders (4261 train, 1036 val). |
| Plate detector (YOLOv8) | 30 (30) | 16 | 640x640 | Auto | 0.20 | Fine-tuned from pretrained `yolov8n.pt`; split from prepared YOLO `train/val` folders (1356 train, 340 val). |

OCR training summary:
| Model | Epochs | Batch size | Image size | Optimizer | Validation split | Notes |
|---|---:|---:|---:|---|---:|---|
| fast-plate-ocr | 30 | 32 | 128x64 | fast-plate-ocr trainer default | 0.10 | Fine-tuned from pretrained OCR checkpoint |

Resource-constrained training note:
- Training in this environment is relatively slow due to limited compute resources, so epoch budgets were intentionally capped for this project timeline.
- Vehicle detector training was limited to 20 epochs (vs. 30 for plate detector); its best recorded epoch was the final epoch (20), so a longer run is worth testing, though improvement is not guaranteed.
- The current settings prioritize reproducible end-to-end completion.

## 4) Quantitative and qualitative evaluation
Source: `artifacts/eval/evaluation_summary.json`.

### Detector metrics
| Detector | Best epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| Vehicle | 20 / 20 | 0.5208 | 0.5274 | 0.5348 | 0.4349 |
| Plate | 30 / 30 | 0.9796 | 0.9899 | 0.9891 | 0.8515 |

Vehicle detector classwise AP@50:

| Class | Label count (EDA) | AP@50 |
|---|---:|---:|
| Bicycle | 681 | 0.468 |
| Bus | 1830 | 0.751 |
| Hatchback | 6094 | 0.615 |
| LCV | 3491 | 0.653 |
| MUV | 1315 | 0.332 |
| Mini-bus | 174 | 0.192 |
| Others | 70 | 0.036 |
| SUV | 2639 | 0.451 |
| Sedan | 3151 | 0.512 |
| Tempo-traveller | 335 | 0.707 |
| Three-wheeler | 10467 | 0.887 |
| Truck | 2596 | 0.642 |
| Two-wheeler | 30211 | 0.869 |
| Van | 443 | 0.372 |
| **all classes (mAP50)** | **63497** | **0.535** |

Interpretation:
- Plate detector is strong and stable, indicating robust localization quality on current data.
- Vehicle detector is the weakest stage and currently the main bottleneck for full end-to-end recall in realistic MLFF traffic.
- Vehicle classwise AP@50 vs label count shows clear long-tail degradation: high for frequent classes (`Three-wheeler` 10467 → 0.887, `Two-wheeler` 30211 → 0.869) and weak for low-support classes (`Others` 70 → 0.036, `Mini-bus` 174 → 0.192, `Van` 443 → 0.372, `MUV` 1315 → 0.332).

### OCR metrics
| Split | N | Exact Match | CER | Off-by-1 | Off-by-2 |
|---|---:|---:|---:|---:|---:|
| Overall | 161 | 0.8509 | 0.0314 | 0.0683 | 0.0497 |
| 1-line | 148 | 0.8581 | 0.0292 | 0.0676 | 0.0473 |
| 2-line | 13 | 0.7692 | 0.0574 | 0.0769 | 0.0769 |

Interpretation:
- OCR exact match is 0.8509 overall; the 2-line subset has lower exact match (0.7692) and higher CER (0.0574) than the 1-line subset (0.8581 and 0.0292, respectively).
- The 2-line result is based on only 13 samples, so it is a small and potentially unstable estimate; increase evaluation coverage before drawing strong conclusions about that subgroup.
- Off-by-1 errors exceed off-by-2 overall (0.0683 vs. 0.0497), while the two rates are equal for the 2-line subset (both 0.0769).

### Quantitative training diagnostics (curves and confusion matrices)

Note: OCR training did not produce comparable per-epoch visualization plots in the available artifacts for this submission, so curve-based diagnostics here are limited to detector runs.

Vehicle detector (epoch-wise losses/metrics):
![Vehicle training curves](figures/training/vehicle_detector_results.png)

Plate detector (epoch-wise losses/metrics):
![Plate training curves](figures/training/plate_detector_results.png)

Vehicle detector PR curve:
![Vehicle PR curve](figures/training/vehicle_detector_pr_curve.png)

Plate detector PR curve:
![Plate PR curve](figures/training/plate_detector_pr_curve.png)

Vehicle detector confusion matrix (normalized):
![Vehicle confusion matrix](figures/training/vehicle_confusion_matrix_normalized.png)

Plate detector confusion matrix (normalized):
![Plate confusion matrix](figures/training/plate_confusion_matrix_normalized.png)

### Qualitative prediction examples

Vehicle detector validation sample (ground truth vs prediction):
![Vehicle val labels](figures/training/vehicle_val_batch0_labels.jpg)
![Vehicle val prediction](figures/training/vehicle_val_batch0_pred.jpg)

Plate detector validation sample (ground truth vs prediction):
![Plate val labels](figures/training/plate_val_batch0_labels.jpg)
![Plate val prediction](figures/training/plate_val_batch0_pred.jpg)

## 5) Failure clustering and analysis
Failure analysis is summarized separately for vehicle detection, plate detection, and OCR, with links to the EDA label distribution in `reports/eda_summary.json`.

| Stage | Main failure mode | EDA evidence | Mitigation priority |
|---|---|---|---|
| Vehicle detector | Head-class bias + tail-class misses | Strong class imbalance (`Two-wheeler`: 30211 vs `Others`: 70, `Mini-bus`: 174), classwise AP@50 spread (`Two-wheeler`: 0.869 vs `Others`: 0.036), 51 degenerate boxes, dense scenes up to 59 vehicles/image | Class-aware sampling/reweighting and dense-scene hard negatives; prioritize tail classes with lowest AP@50 |
| Plate detector | Potential distribution overfit despite high metrics | Single-class data with source concentration (`olx` 602, `google` 440, `video` 654) and 55 duplicate groups (112 images) | Validate on disjoint domain-shifted holdout; reduce duplicate leakage; stratify by source subset |
| OCR | Two-line degradation + confusable-character errors | Two-line underrepresentation (164 vs 1532 one-line), 86 invalid labels (5.07%), high incidence of confusable glyphs (`0/1/2/5/6/8/B/D/L/S`) | Increase two-line-focused training, filter noisy labels, and add decoding constraints |
| End-to-end pipeline | Upstream error propagation to OCR | Vehicle detector is the lowest-performing stage (Precision 0.5208, Recall 0.5274) | Re-profile full chained pipeline and prioritize upstream vehicle-detection improvements |

### 5.1 Vehicle detector failure patterns (multi-class imbalance effects)
Observed metric profile:
- Vehicle detector is the weakest stage (Precision 0.5208, Recall 0.5274, mAP50 0.5348).
- Vehicle detector training was intentionally stopped early at 20 epochs (resource/timeline constrained), so optimization was not fully exhausted and additional epochs are likely to improve this stage.

Relation to class distribution in EDA:
- The UVH-26 vehicle split is strongly imbalanced: high-frequency classes include `Two-wheeler` (30211), `Three-wheeler` (10467), `Hatchback` (6094), while minority classes include `Van` (443), `Tempo-traveller` (335), `Mini-bus` (174), and `Others` (70).
- Classwise AP@50 aligns with this imbalance: frequent classes perform better (`Three-wheeler` 0.887, `Two-wheeler` 0.869), while tail classes are weaker (`Others` 0.036, `Mini-bus` 0.192, `Van` 0.372, `MUV` 0.332).
- EDA also shows annotation quality stress points that can hurt localization consistency: 51 degenerate boxes and `mv_st_annotation_agreement` of 0.9464 (i.e., non-trivial category mismatch rate).

Likely failure clusters:
- Tail-class misses (especially `Mini-bus`, `Tempo-traveller`, `Van`, `Others`).
- Class confusion among visually similar classes (`Hatchback`/`Sedan`/`SUV`, `LCV`/`Truck`).
- Reduced recall in dense scenes (up to 59 vehicles/image in EDA), where occlusion and scale variation are stronger.

Confusion-matrix evidence (from normalized matrix):
- The strongest off-diagonal confusions are between semantically close classes.
- `Bicycle` and `Two-wheeler` are frequently confused with each other.
- `Bus` and `Mini-bus` show notable cross-confusion.
- Different passenger car types (`Hatchback`, `Sedan`, `SUV`, `MUV`) overlap substantially.
- `Truck` and `LCV` also show meaningful two-way confusion.

Actions:
- Apply class-aware sampling or loss reweighting for long-tail classes.
- Add targeted improvement cycles for lowest-AP classes first (`Others`, `Mini-bus`, `MUV`, `Van`).
- Extend training duration beyond 20 epochs (with early-stopping safeguards) to improve convergence and recover recall on hard samples.
- Add targeted hard-negative and dense-traffic samples for MLFF scenarios.
- Include more examples of easily confusable classes.

### 5.2 Plate detector failure patterns (distribution fit and overfitting risk)
Observed metric profile:
- Plate detector is very strong on current evaluation (Precision 0.9796, Recall 0.9899, mAP50 0.9891).

Relation to data distribution in EDA:
- Plate detection is single-class, so success depends heavily on visual diversity rather than class taxonomy.
- EDA indicates dataset concentration patterns (`olx`: 602, `google`: 440, `video`: 654) and duplicate groups (55 groups covering 112 images), which may make validation behavior optimistic for seen-style distributions.

Overfitting risk statement:
- Given the near-ceiling validation metrics and concentrated source distribution, the plate detector may have partially overfit to the available data style/quality profile.
- This does not invalidate current results, but it increases risk of performance drop under domain shift (night glare, motion blur, unusual viewpoints, unseen camera pipelines).

Actions:
- Validate on a disjoint holdout with stronger domain shift characteristics.
- Reduce duplicate-like leakage across splits and add more hard conditions (blur, low-light, long-range plates).
- Track precision/recall by source subset to detect distribution-specific sensitivity.

### 5.3 OCR failure patterns (layout + character-level errors)
Observed metric profile:
- Overall OCR exact match is 0.8509 with CER 0.0314 across 161 samples.

Relation to label distribution in EDA:
- The EDA corpus contains 164 two-line labels versus 1532 one-line labels. The current OCR evaluation also has limited two-line coverage (13 two-line vs. 148 one-line samples).
- In this evaluation, exact match is 0.8581 for 1-line and 0.7692 for 2-line plates; CER is 0.0292 and 0.0574, respectively. The small 2-line sample means this gap should be rechecked on a larger holdout.
- Format validity in EDA shows 86 invalid labels (5.07%), which can introduce supervision noise if not filtered.
- Confusable-character prevalence in EDA (`0`, `1`, `2`, `5`, `6`, `8`, `B`, `D`, `L`, `S`, etc.) matches observed near-miss/off-by-1 error patterns.

Likely failure clusters:
- Two-line layout degradation (stacked text geometry and crop normalization sensitivity).
- Character substitutions among confusable glyph families (`0/O/D/Q`, `8/B`, `1/I`, `5/S`).
- Prefix corruption in early state/region tokens for some samples.

Actions:
- Increase two-line-focused sampling and augmentation.
- Continue filtering invalid-format labels and add targeted cleanup for noisy annotations.
- Add decoder constraints/post-validation using known registration-format priors.

### 5.4 Cross-stage propagation
- Vehicle detector remains the main upstream bottleneck; end-to-end recall will be bounded by missed vehicles before plate/OCR stages run.
- OCR metrics here are crop-driven, so production behavior should be re-profiled with full pipeline coupling (detect → plate → OCR) under MLFF conditions.

## 6) Edge deployment considerations (NVIDIA Orin NX 16GB)
### Why this architecture
- Two-stage detector + OCR is easier to optimize and debug per stage than a monolith.
- Plate detector is already strong (high precision/recall), reducing downstream OCR burden.

### Practical optimization plan
1. Export detector and OCR inference models to TensorRT-compatible forms where feasible.
2. Start with FP16 for stable latency/accuracy trade-off.
3. Evaluate INT8 for detector first (calibration set from highway frames).
4. Use batch-1 / small micro-batches per stream to control tail latency.
5. Pipeline scheduling: async decode → detect → crop → OCR, with bounded queues.

### Risks and mitigations
- MLFF throughput bottlenecks: mitigate with stream-aware frame skipping and tracker-assisted inference gating.
- Night glare/motion blur: mitigate with data augmentation and camera-side tuning.
- Two-line OCR fragility: prioritize model/data improvements before aggressive quantization.

## 7) Actionable next steps
The following actions are prioritized for the next iteration and written as execution-ready work items.

### Priority 1: Improve vehicle detector reliability
1. Extend training beyond 20 epochs with early stopping and monitor classwise AP@50 each checkpoint.
2. Run class-aware sampling/reweighting focused on low-AP classes (`Others`, `Mini-bus`, `MUV`, `Van`).
3. Add targeted hard examples for confusable pairs (`Bicycle`/`Two-wheeler`, `Bus`/`Mini-bus`, `LCV`/`Truck`, and car-type overlaps).

Expected outcome:
- Higher recall and mAP50 on tail/confusable vehicle classes, reducing upstream misses.

### Priority 2: Improve OCR robustness on hard subsets
1. Increase two-line plate representation via focused augmentation and sampling curriculum.
2. Keep strict filtering/cleanup of invalid-format OCR labels before fine-tuning.
3. Add decoding/post-validation constraints for common state/region prefix patterns.

Expected outcome:
- Better two-line exact-match rate and lower CER, especially for off-by-1 dominated errors.

### Priority 3: Validate generalization and reduce overfit risk
1. Create a disjoint holdout split with stronger domain shift (night, blur, long-range, viewpoint variation).
2. Reduce duplicate-like leakage across train/val/test partitions.
3. Report metrics by source subset (`olx`, `google`, `video`) to identify distribution-specific weaknesses.

Expected outcome:
- More realistic deployment confidence and earlier detection of domain-shift failure modes.

### Priority 4: Edge deployment readiness on Orin NX
1. Export detector + OCR models to deployment-ready formats and benchmark FP16 first.
2. Evaluate INT8 for detector with calibration frames from target traffic conditions.
3. Implement stream-aware frame skipping + tracker-assisted inference gating in profiling loop.

Expected outcome:
- Stable throughput/latency under MLFF load without major accuracy collapse.

### Priority 5: Standardize EDA and data curation in FiftyOne
1. Move the current EDA pipeline into FiftyOne-native workflows (for example: plugins/operators) so EDA can be reused across datasets and iterations.
2. Standardize all training/eval datasets into a consistent schema inside the FiftyOne data layer before model-stage export.
3. Use FiftyOne curation capabilities for duplicate review, anomaly triage, subset selection, and scenario-focused sample mining.
4. Use FiftyOne visualization tools for class balance, error exploration, and split-quality auditing.

Expected outcome:
- Higher reusability of the EDA stack, faster iteration on data quality, and more reliable dataset selection/curation for model improvements.
