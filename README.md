PhishGuard B3-ACI-QD

AI-Based Phishing URL Detection with Conformal Prediction, Adaptive Calibration, and Query Defense

Overview

PhishGuard B3-ACI-QD is an academic cybersecurity graduation project designed to detect potentially phishing URLs using machine learning. The project investigates how URL-based classification can be combined with uncertainty estimation and adaptive calibration to support more reliable security decisions.

Project Objectives

• Detect potentially phishing URLs using machine learning.
• Extract lexical and structural information from URLs.
• Investigate prediction uncertainty using conformal prediction.
• Support adaptive calibration and query defense.
• Evaluate classification performance and potential model bias.

System Architecture

The following diagram is a high-level overview, not a complete specification of the research architecture.

flowchart TD
    A[Input URL] --> B[URL Feature Extraction]
    B --> C[Machine Learning Classifier]
    C --> D[Prediction Calibration and Uncertainty Estimation]
    D --> E[Local Decision Policy]
    E --> F[Detection Result]
    Q[Query Defense] -.-> E

Research Methodology

The project uses a staged experimental workflow, including data auditing, feature engineering, model training, validation, calibration, and independent evaluation. Training, validation, calibration, and final testing are kept separate according to the research protocol. The system is intended to use local machine-learning-based decisions without relying on an external URL reputation API at inference time.

Evaluation

The evaluation considers accuracy, precision, recall, F1-score, prediction uncertainty, and performance across different URL characteristics. Verified numerical results may be added when approved for public release.

Repository Contents

• scripts/ — Python research and implementation scripts.
• README.md — Project documentation.
• LICENSE — Repository license.
• .gitignore — Git exclusion rules.

The full research datasets, private experimental artifacts, trained models, and internal configurations are not included in this public documentation. The public repository may not currently contain everything needed to reproduce the full research pipeline.

Getting Started

This is a research-stage repository. Review the available Python scripts before running them. A verified dependency list, reproducible setup instructions, and a public demonstration can be added after the release configuration has been reviewed.

Responsible Use

PhishGuard is intended for defensive cybersecurity research and education. Detection results are probabilistic and should not be treated as a guarantee that a URL is safe. Use the software only in authorized environments.

Project Status

Academic graduation project — research and development.

License

See the LICENSE file for the terms applicable to the published repository code. Third-party datasets and other materials may have separate licensing terms
