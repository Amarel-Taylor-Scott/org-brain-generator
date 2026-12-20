# Attribution, Prior Art, and Originality Notice

This repository contains **original, clean-room Python standard library implementations** written for `org-brain-generator` under the MIT License (`LICENSE`). No third-party source code is copied or vendored into `src/` or `config/`.

Where algorithms, modeling patterns, or epistemic concepts draw on established public scholarship, engineering standards, or open specifications, credit is explicitly attributed below:

| Concept Used in This Project | Foundational Author(s) / Standard | Reference | How Our Implementation Differs |
| :--- | :--- | :--- | :--- |
| JSON Canonicalization (`JCS`) | A. Rundgren, B. Jordan, S. Erdtman | IETF RFC 8785 (2020) | Applied conceptually to deterministic config/receipt serialization using Python stdlib `json`. |
| Signed Feature Hashing ("Hashing Trick") | K. Weinberger, A. Dasgupta, J. Langford, A. Smola, J. Attenberg | ICML 2009, *Feature Hashing for Large Scale Multitask Learning* | Pure-stdlib offline vector projection substituting `blake2b` digests for cross-run/cross-OS determinism plus word/char n-gram weighting. |
| Dual-Channel Belief, Disbelief, and Explicit Uncertainty | G. Shafer (1976); A. Josang (2016) | *A Mathematical Theory of Evidence*; *Subjective Logic* | Grid-governed `0..100` `support_strength` and `refutation_strength` with explicit `null` (`unknown`) kept separate from `0` and harmonic tension index. |
| Disconfirmation-First Hypothesis Analysis | R. J. Heuer Jr. (1999) | *Psychology of Intelligence Analysis* (Analysis of Competing Hypotheses) | Encoded structurally in `contention_probe` and `falsification_check` across reusable situation question sets. |
| Proper Scoring & Calibration Error | G. W. Brier (1950); C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger (2017) | *Monthly Weather Review* 78(1); ICML 2017, *On Calibration of Modern Neural Networks* | Implemented in `evaluate_calibration` returning Brier Score, Brier Skill (`0..100`), ECE, and sharpness. |
| Multi-Objective Non-Dominated Frontiers | V. Pareto (1896) | Pareto optimality concept | Implemented as pure-stdlib `_dominates` filtering across configurable `pareto_objectives` (`confidence`, `strength`, `expected_value`, `-tension_index`, `-blast_radius`). |
| Bitemporal & Slowly Changing Dimensions (SCD Type 2) | R. Kimball & M. Ross; R. T. Snodgrass | *The Data Warehouse Toolkit*; *Developing Time-Oriented Database Applications in SQL* | Emitted in generated SQLite/SQL DDL (`effective_from`, `effective_to`, `is_current`) preserving historical versions. |
| Conflict-Free Replicated Data Types (CRDT) & Logical Clocks | L. Lamport (1978); M. Shapiro, N. Preguica, C. Baquero, M. Zawirski (2011) | *CACM* 21(7); SSS 2011 *Conflict-Free Replicated Data Types* | Implemented cleanly in generated multi-writer `brain_runtime.py` event merge logic with deterministic tie-breaking. |
| Provenance Lineage Modeling | L. Moreau, P. Missier et al. | W3C PROV-O Recommendation (2013) | Conceptual basis for `root_source_id`, `echo_duplication_ratio`, and epistemic origin labels (`measured`, `inferred`, `modeled`, `synthetic`, `unknown`). |
| BM25 Full-Text Ranking & Embedded SQL | S. Robertson & H. Zaragoza (2009); D. R. Hipp | *Foundations and Trends in IR*; SQLite FTS5 | Accessed strictly through Python's bundled `sqlite3` module without vendoring SQLite source. |
| Domain-Agnostic Configuration Grids & Boundary Guards | Open internal design (Teleion Labs) | `NodeGrid` + `GridLedger` + `ParameterBounds` | Zero hardcoded tuning literals enforced mechanically by `ZeroHardcodedValuesAstGate`. |

## Anti-Plagiarism & Clean-Room Policy

1. **Zero copy-paste source reuse:** Every module in `src/` is authored from first principles using only the Python standard library.
2. **Explicit prior-art credit:** Conceptual inspirations, academic papers, and IETF/W3C standards are cited whenever referenced in documentation or release notes.
3. **No deceptive endorsements:** Mention of a standard, paper, or cloud provider adapter slot (`edge_managed_embed`, `cloud_api_embed`, `cloud_iam_embed`, `external_https_embed`) does not imply affiliation, sponsorship, or endorsement.
4. **License preservation:** Derived MIT/Apache/BSD works mirrored alongside this repository must retain their upstream `LICENSE` and copyright headers verbatim.
5. **Measured vs. modeled vs. synthetic transparency:** Never present synthetic showcase datasets, modeled priors, or projected conversions as measured empirical outcomes.

## Reporting an Attribution Issue

If any file, reference, or concept appears missing an appropriate credit or overlaps an upstream license obligation, open an issue in the repository tracker with the file path, upstream reference, and suggested notice text so it can be corrected promptly.
