# Reference verification progress (for continuity)
- File: candidates.csv — every row verified on 4 criteria: year 2020–2026; journal in Scopus (SJR page via search restricted to scimagojr.com, source id recorded); fully-OA journal (DOAJ / SJR "open access" flag / licence); DOI resolved via https://doi.org/api/handles/<doi> (responseCode 1) or doi.org 302.
- Method notes: doi.org rate-limits -> one request per ~20 s. DOAJ API via WebFetch works: https://doaj.org/api/search/articles/bibjson.title:(...) AND bibjson.year:[2021 TO 2026]?pageSize=30 (keep URL short).
- SJR: WebSearch with allowed_domains=["scimagojr.com"], several journal names per query.
- Excluded by rule: MDPI journals (Diagnostics, Mathematics, Bioengineering, Biomimetics, Sensors, Applied Sciences, J Imaging...), arXiv (e.g., arXiv 2603.17304 OASIS leakage 3D CNN — relevant but uncitable).
- Exception category (to flag to authors): OASIS-1 primary citation (Marcus et al. 2007, required by OASIS data-use terms; pre-2020), CEC2017/2022 technical reports, Mendeley dataset (DOI 10.17632/3r8hw8wmmk.1, not Scopus).
- Still needed (~20): MCI/clinical, hippocampal/ventricular atrophy anatomy, metaheuristic benchmarking critique / no-free-lunch, statistical testing, XGBoost/SVM medical, class imbalance, retraction screening.
- Brain Informatics: SJR 2025 1.413 Q1 (target-journal candidate).
- 2026-12-01: 60 references verified 4/4 (candidates.csv; reference_verification_table.csv). 85%+ from 2023-2026.
- TODO at formatting time: full author lists (many rows have first author only) — fetch from DOAJ/PMC; exact article numbers for Sci Rep/Frontiers items; retraction screen (none flagged in DOAJ titles so far).
