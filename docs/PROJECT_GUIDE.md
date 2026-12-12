# Project story and examiner demonstration

## The project claim

**SONIC: an explainable machine-learning workbench for acoustic fire-extinction experiments.**

It answers three different questions with appropriately different targets and units of analysis: will a recorded trial extinguish, how much airflow accompanies an acoustic setting, and which settings resemble each other? The value is the controlled comparison, interactive investigation, and traceable evidence.

## A seven-minute demonstration

1. **Overview (45 seconds).** State the research questions. Show the real trial count and unique setting count. Explain why a row-wise split would mix the same apparatus setting across partitions.
2. **Prediction studio (90 seconds).** Load an observed trial. Run all classifiers. Change frequency or airflow and rerun. Explain that this is a what-if estimate and independent controls can produce unsupported combinations. Show a nearby recorded trial and why agreement is not confidence.
3. **Model arena (90 seconds).** Compare scaled and unscaled KNN, logistic with/without PCA, and the four SVM kernels. Explain why the champion stays the validation winner even if another model edges ahead on the test set. Inspect false positives: predicted extinction when the flame remained lit.
4. **Regression (45 seconds).** Compare the straight-line baseline with polynomial degrees and a tree. Show residuals. Explain that this is setting-level airflow estimation, not extinction probability or extinction time.
5. **Cluster explorer (60 seconds).** Switch K-means to DBSCAN. Explain noise, silhouette, and why two-dimensional PCA is only a projection. Explain that extinction labels were attached after clustering for interpretation.
6. **Feature and learning labs (60 seconds).** Show permutation importance and one feature selector. Point to an Apriori rule with support/confidence/lift. Show the finite concept-learning trace and a contradiction that empties the hypothesis space.
7. **RL and reproducibility (30 seconds).** State plainly that the grid is a simulated MDP. Explain one Bellman update, then download the JSON report and show the syllabus map.

## Architecture

```mermaid
flowchart LR
  X[Supplied XLSX] --> T[Audit and grouped splits]
  T --> M[Train and validation selection]
  M --> E[Fixed configurations evaluated on test]
  E --> A[Joblib models and JSON report]
  A --> API[FastAPI]
  UI[Browser workspace] --> API
  API --> DB[(SQLite prediction history)]
  API --> UI
```

The UI has no fabricated metrics and no external chart service. FastAPI serves the frontend from the same origin, so there is no separate frontend process or CORS configuration. Training stays offline from inference; artifacts are loaded at startup. Restart the server after retraining.

## Questions worth preparing for

**Why does the supplied data differ from counts found online?** The app reports the actual supplied file and records its checksum. It audits 17,442 rows and 1,026 acoustic settings; do not substitute a literature count from a different version.

**Is AIRFLOW leakage?** It is valid only when the deployment scenario includes a measured airflow reading before making the classification. If predicting from speaker controls alone, it changes the task. Define and evaluate a separate controls-only model rather than silently filling airflow from another model.

**Why not choose the highest test score?** That would turn the final test into a selection set. Validation chooses the champion. Test results compare the fixed candidates after their configurations are frozen.

**Are the probabilities trustworthy?** They are model probabilities, currently uncalibrated. Calibration curves and group-aware calibration would be a useful extension. SVM outputs are shown as margins rather than invented probabilities.

**Why use MultinomialNB on these measurements?** It is a syllabus comparison using nonnegative scaled inputs; its count-generation assumption is not a natural physical model of these measurements. GaussianNB is also included, and its conditional independence assumptions are limited by correlated acoustic features.

**Why can the version space become empty?** The deliberately small conjunctive hypothesis language cannot represent every noisy or conflicting outcome after discretization. That is evidence about inductive bias, not a program failure.

**Does the RL policy extinguish a real flame?** No. There are no sequential trajectories in the file. States, adjacent moves, and step penalties are an illustrative model; only reward fractions come from training observations.

**What does the model generalize to?** Unseen distance–frequency combinations within one experimental grid under the supplied apparatus and measured-input conditions. New equipment, new fuel chemistry, or out-of-range settings require independent data.

## Extension plan for a larger submission

| Extension | Concrete work | Evidence required |
|---|---|---|
| Controls-only predictor | Train without measured AIRFLOW and DESIBEL; compare with measured-input model | Same group splits, separately reported metrics |
| Calibration and abstention | Group-aware calibration, reliability plot, abstain when unsupported | Brier score, coverage/error tradeoff on an untouched evaluation set |
| Transfer and few-shot | Define source/target fuel domains; compare source initialization with scratch fits on fixed target budgets | Multiple seeds, held-out target settings, no source/target setting leakage |
| Unsupervised neural learning | Autoencoder fit on development acoustic settings; inspect reconstruction/latent clustering | Reconstruction on held settings, compare with PCA |
| Multimodal | Collect synchronized flame images and acoustic recordings for each experiment | Paired data, consent/licensing, experiment-level splits, modality ablation |
| TinyML | Distill a compact model, quantize and deploy to a microcontroller | Device RAM/flash, real inference latency, accuracy after quantization |
| Physical experiment | Use institutional supervision and an approved apparatus protocol | Independent apparatus trials and measured outcomes; no claim from this web simulation |
| Public deployment | Containerization, request limits, monitoring, artifact versioning, authentication if shared history is retained | Deployment tests, privacy and security review, rollback procedure |

## Assignment adaptation

The brief contains different datasets for different assignments (tumor, Spotify, gas sensor, banking, synthetic curves). This project adapts the techniques to the acoustic dataset; it does not claim to reproduce every exact assignment grid. K and tree-depth variants are compact validation experiments. Regression includes degree four and SVR, which extend the original notebook. The app's K-means uses the library implementation; the original notebook retains the from-scratch version for explanation.

Do not describe all advanced syllabus phrases as implemented. The live syllabus map lists the covered methods and marks simulation and future work explicitly.
