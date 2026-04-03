# ML Plan for April: Bearing Fault Diagnosis and Pre-Prognostics

## 1. Introduction and Current State
Based on the recent feedback, the feature extraction pipeline has been fully updated. The dataset now includes a comprehensive set of predictors spanning Time, Frequency, and Time-Frequency domains. 

Specifically, we have successfully integrated:
*   **Time-domain:** Statistical moments, RMS, Crest Factor, etc.
*   **Frequency-domain:** Top 5 dominant peaks (frequency & amplitude), and customized band energies (0-500 Hz, 500-2000 Hz, 2000+ Hz).
*   **Time-Frequency:** Short-Time Fourier Transform (STFT) tracking energy over time and maximum frequencies.

Crucially, **labels for ML inputs have been accurately constructed and attached to each row**. The outputs now strictly define:
1.  **Fault Status:** `FAULT` or `NO_FAULT`
2.  **Bearing Type:** `FAN_END` or `DRIVE_END`
3.  **Fault Location:** `INNER_RACE`, `OUTER_RACE`, or `BALL`
4.  **Fault Diameter:** 0.007, 0.014, 0.021, or 0.028 inches

With the structural and label foundation solidified, our primary ML focus for April will cover Feature Selection, Fault Classification, Evaluation, and laying the groundwork for RUL (Remaining Useful Life).

---

## 2. ML Pipeline Milestones (Targeting April)

### Milestone 1: Data Preparation & Exploration (Week 1)
*   **Data Splitting:** Design robust cross-validation schemes (e.g., Stratified K-Fold based on `Fault Location` and `Fault Diameter`). To prove generalizability, we will evaluate splits isolating specific Motor Loads (e.g., Train on 0, 1, 2 HP; Test on 3 HP).
*   **Preprocessing:** Implement data scaling logic (Standardization/Min-Max) fitting only on the training set to prevent data leakage.

### Milestone 2: Feature Selection & Dimensionality Reduction (Week 2)
*   Given the vast number of constructed features, we will apply **Feature Importance** algorithms (via initial Random Forest models) or statistical variance thresholding to drop non-informative features.
*   **Correlation Analysis:** Drop highly collinear features (e.g., if multiple frequency peaks correlate heavily with RMS) to improve model robustness and inferencing time.

### Milestone 3: Baseline Diagnostic Classification (Week 3)
*   **Binary Classification (Detection):** Model whether the signal has a `FAULT` or `NO_FAULT`. Should be highly accurate (near 100%) and acts as the trigger for the prognostic pipeline.
*   **Multi-class Classification (Diagnosis):** For segments with `FAULT=True`, predict the precise `Fault Location` and `Fault Diameter`.
*   **Algorithm Candidates:** Support Vector Machines (SVM) for linear separability testing and Random Forest/XGBoost for non-linear, robust boundary mapping.

### Milestone 4: Advanced Modeling & Analysis (Week 4)
*   **Time-Frequency Specific Analysis:** Leverage the STFT dynamic features iteratively. If traditional ML hits an accuracy ceiling, briefly explore sequential networks (1D-CNN) using raw arrays.
*   **Evaluation:** Strict reporting of Precision, Recall, and F1-Scores. We will highlight the confusion matrix to see if the model frequently confuses specific diameter sizes or adjacent fault types.

### Post-April Transition (Prognostics / RUL Preview)
*   While accurate diagnosis is the immediate priority, we will investigate the **"Energy over time" (STFT)** and overall signal RMS trajectory.
*   We aim to map a monotonic progression variable across differing fault diameters which will serve as our custom **Health Index (HI)** for future Remaining Useful Life predictions.
