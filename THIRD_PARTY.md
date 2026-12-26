# Third-Party Notices and Attribution

`Dou292/moon_hdbscan` is an independent, clean-room MoonBit implementation licensed under **Apache-2.0**. The runtime library has **zero external Mooncakes dependencies** and **zero C/JS FFI bindings**, relying exclusively on the MoonBit standard library (`moonbitlang/core`).

## 1. Published Algorithms & Specifications Referenced

The mathematical definitions implemented in this repository are based on the following peer-reviewed publications:

- **HDBSCAN / Condensed Tree / EOM**: Ricardo J. G. B. Campello, Davoud Moulavi, and Jörg Sander, *"Density-Based Clustering Based on Hierarchical Density Estimates"*, PAKDD 2013.
- **GLOSH & Unified Framework**: Ricardo J. G. B. Campello, Davoud Moulavi, Arthur Zimek, and Jörg Sander, *"Hierarchical Density Estimates for Data Clustering, Visualization, and Outlier Detection"*, ACM TKDD 2015.
- **Accelerated Dual-Tree Borůvka HDBSCAN**: Leland McInnes and John Healy, *"Accelerated Hierarchical Density Based Clustering"*, ICDMW 2017.
- **Hybrid `cluster_selection_epsilon` (HDBSCAN($\hat{\varepsilon}$))**: Claudia Malzer and Marcus Baum, *"A Hybrid Approach to Hierarchical Density-Based Cluster Selection"*, IEEE MFI 2020.
- **DBCV (Density-Based Clustering Validation)**: Davoud Moulavi, Pablo A. Jaskowiak, Ricardo J. G. B. Campello, Arthur Zimek, and Jörg Sander, *"Density-Based Clustering Validation"*, SDM 2014.

## 2. External Reference Oracles (Development Verification Only)

No source code from the following packages is copied or bundled into this repository. They are used solely as external black-box differential testing oracles during verification:

- **scikit-learn** (`sklearn.cluster.HDBSCAN`, BSD-3-Clause): https://github.com/scikit-learn/scikit-learn
- **SciPy / NumPy** (BSD-3-Clause): https://scipy.org / https://numpy.org

## 3. Public Evaluation Datasets

Datasets stored under `datasets/` (when added for reproducible evaluation) record exact source URLs, licenses, and SHA-256 checksums:

- **Palmer Penguins** (`CC0-1.0` Public Domain Dedication): Horst, Hill, and Gorman (2020), https://github.com/allisonhorst/palmerpenguins
- **UCI Iris** (`CC BY 4.0`): Fisher (1936), UCI Machine Learning Repository
- **UCI Wine** (`CC BY 4.0`): Aeberhard, Coomans, and de Vel (1991), UCI Machine Learning Repository
- **UCI Breast Cancer Wisconsin** (`CC BY 4.0`): Wolberg, Mangasarian, Street, and Street (1995), UCI Machine Learning Repository
