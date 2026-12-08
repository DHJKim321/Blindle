# Blindle

**A blind wine tasting game powered by machine learning and probabilistic inference.**

Blindle is a Wordle-inspired wine guessing game in which a player and a machine learning model attempt to identify a wine from six progressively revealing sensory clues. Both receive the same information, in the same order, and make predictions under the same constraints.

The project explores whether the sensory information contained in wine tasting notes can be transformed into structured, interpretable evidence for grape variety classification, and how predictive uncertainty changes as more evidence becomes available.

Blindle combines natural language processing, sensory knowledge representation, probabilistic classification and interactive game development in a small, locally runnable research project.

> **Status:** Early-stage development. The game concept and initial ML pipeline have been defined, and exploratory work on wine sensory vocabularies has begun. The architecture, models, experiments and interface described below are development targets, not claims of completed functionality or measured performance.

## 1. Motivation

Blind tasting involves identifying a wine by reasoning from incomplete and often ambiguous sensory information. Characteristics such as acidity, tannin, body, fruit aromas and texture can provide useful evidence, but few characteristics uniquely identify a grape variety.

Blindle translates this process into a text-based game and an applied machine learning problem. Rather than simply classifying an entire tasting note, the model must make and revise predictions as individual clues are disclosed.

The project investigates several questions:

- How much information about grape variety can be recovered from structured tasting notes?
- Can a model make useful predictions when most sensory attributes are unknown?
- Which characteristics are most informative for distinguishing similar grape varieties?
- Does revealing clues in a particular order change the difficulty of a puzzle?
- How do human guesses compare with machine predictions when both have access to identical evidence?

The aim is not to build a definitive artificial sommelier, but to develop a transparent and enjoyable experiment in learning from partial sensory evidence.

## 2. The game

Each puzzle represents a wine drawn from a held-out set of tasting notes. In the initial version, the player must identify its **grape variety** from a fixed set of approximately ten eligible varieties.

A game consists of up to six rounds:

1. A sensory clue is revealed.
2. The player submits a guess from the supported varieties.
3. The ML opponent independently generates a prediction using the same cumulative clues.
4. If necessary, another clue is revealed and the process repeats.
5. The round concludes when the player guesses correctly or exhausts the six clues; the answer and the model's prediction history are then revealed.

The proposed comparison records the first round at which each competitor identifies the correct variety. The opponent can be evaluated across all six rounds offline even when the player finishes early. Details of scoring, ties and in-game feedback remain open design decisions; feedback must not give either competitor an informational advantage.

### Illustrative puzzle

The following is a fictional example, not an extracted review or a validated prediction.

| Round | New clue |
| --- | --- |
| 1 | Red fruit aromas |
| 2 | Light to medium body |
| 3 | Red cherry and raspberry |
| 4 | Relatively low tannin |
| 5 | Pronounced acidity |
| 6 | Earthy and floral undertones |

**Illustrative answer:** Pinot Noir.

Several varieties could plausibly match these clues. The game asks the player to identify the dataset's recorded answer, rather than treating a sensory profile as unique proof of grape identity.

### Player experience

The intended interface is deliberately simple: a progressively revealed clue list, a grape selection or guess input, a record of previous guesses and a final human-versus-model comparison. An end-of-game explanation can show how the model's probability distribution changed throughout the puzzle. Opponent predictions should not be displayed before the player commits their guess, so they cannot influence the comparison.

## 3. Project scope

The minimum viable product (MVP) is intentionally narrow:

- Approximately ten common, sufficiently represented single-grape varieties, selected after dataset analysis.
- Six sensory clues per puzzle, drawn from review-supported observations.
- A structured sensory extraction and validation pipeline.
- At least one probabilistic classifier and a conventional ML baseline.
- Predictions based only on the information revealed so far.
- Offline evaluation, a playable command-line prototype and subsequently a lightweight web interface.

Region, country, vintage, producer, appellation, blend composition and production method are not initial prediction targets. Expanding to these tasks is a possible later direction, not a requirement for the first release.

The project is designed to run on existing consumer hardware (an NVIDIA RTX 2070 for local model inference where useful), using free data sources and open-source software, without paid APIs, cloud infrastructure or physical tasting experiments.

## 4. Data

The intended starting dataset is the Wine Enthusiast Wine Reviews dataset distributed on Kaggle (`winemag-data-130k-v2.csv`), containing approximately 130,000 wine reviews.

| Dataset field | Intended use |
| --- | --- |
| `description` | Source text for sensory feature extraction |
| `variety` | Supervised target label |
| `title`, `winery`, `designation` | Internal identification, grouping and leakage checks |
| `country`, `province`, `region_1`, `region_2` | Exploratory analysis and dataset auditing |
| `points`, `price`, reviewer metadata | Optional exploratory analysis; excluded from gameplay inputs |

The dataset includes blends, broader wine categories, rare labels and uneven class frequencies. The initial class set should be chosen after analysing label support and the quality of available tasting notes. Blends and ambiguous categories should be excluded from the single-grape MVP unless a defensible mapping exists.

### Preparation and quality control

- Remove missing descriptions and labels, and investigate duplicates and near-duplicates.
- Assign stable record identifiers and preserve source provenance.
- Normalise eligible variety labels and document exclusion criteria.
- Remove explicit identifying information from inputs, including grape names, producer names, appellations, geographic identifiers and vintage references where they could reveal the answer.
- Group duplicate or closely related wine records where feasible before creating train, validation and test partitions.
- Reserve held-out records for evaluation and gameplay; do not use them to learn feature likelihoods, tune models or select clue-ordering parameters.

The extraction model should not receive the target variety or other answer-revealing metadata. Generated clues must also be checked for leakage; simply excluding metadata columns does not prevent grape names or appellations from appearing within the review itself.

Dataset access, redistribution and attribution are subject to the original source's terms. The project should distribute code and permissible derived artifacts rather than assume that raw review text can be republished freely.

## 5. Sensory knowledge representation

Free-text reviews contain highly variable language. Blindle aims to represent this language using a controlled sensory vocabulary inspired by systematic wine tasting frameworks and existing wine ontologies.

Exploratory inspection of an OWL wine ontology has included named aroma individuals and their class assertions for smelling and tasting steps. The next step is to determine which ontology concepts can be reused as a practical vocabulary, rather than importing every ontology axiom into the game. The exact ontology source, licence, version and mapping rules should be recorded before adoption. Blindle does not claim to implement an official WSET assessment or an ontology reasoner.

### Proposed schema

| Feature group | Example attributes |
| --- | --- |
| Appearance | Colour, intensity, clarity |
| Aroma | Citrus, orchard fruit, stone fruit, red fruit, black fruit, tropical fruit, floral, herbal, spice, earth |
| Palate | Sweetness, acidity, tannin, body, alcohol, flavour intensity, finish |
| Texture | Silky, creamy, grippy, astringent |
| Winemaking and development | Oak-related aromas, lees character, oxidation, tertiary characteristics where explicitly supported |

Hierarchical descriptors allow specific terms such as raspberry or cherry to map to a broader red-fruit category. Synonym normalisation should preserve distinctions that matter while reducing vocabulary sparsity. Parent and child descriptors must not be treated as independent repeated evidence without accounting for their relationship.

A fundamental design principle is that **unknown does not mean absent**. A review that does not mention tannin provides no direct evidence about the wine's tannin level. Missing attributes must remain unknown, while explicitly stated absence is represented separately where supported.

### Illustrative structured record

```json
{
  "source_id": "example-001",
  "schema_version": "0.1",
  "appearance": {"colour": null},
  "aroma": {
    "descriptors": ["red_cherry", "raspberry", "violet"],
    "coverage": "partial"
  },
  "palate": {
    "acidity": "high",
    "tannin": null,
    "body": "medium",
    "sweetness": null,
    "alcohol": null,
    "finish": null
  },
  "texture": null,
  "winemaking": null
}
```

This example illustrates the proposed representation; the schema is not final. The supervised label is stored separately from extraction inputs. Feature provenance should retain a supporting text span internally, allowing extracted observations to be audited against the source.

## 6. Natural language processing pipeline

A local language model is intended to transform unstructured wine reviews into validated sensory records. Its role is **information extraction, not wine identification**.

The extraction process should:

1. Accept a cleaned review description without its target metadata.
2. Extract only sensory characteristics supported by the text into a fixed JSON schema.
3. Normalise descriptors using the controlled vocabulary.
4. Validate field types, allowed values, evidence spans and missing-value semantics.
5. Retry malformed outputs within a fixed limit, or retain failed records for inspection.
6. Save validated records with their source identifier, schema version, extraction model and prompt version.

The initial development plan is to manually annotate approximately 50–100 reviews to refine the schema and assess extraction quality, then process a pilot dataset of approximately 1,000 reviews before considering larger-scale extraction.

Evaluation should include manual inspection, descriptor precision and recall where annotated examples permit them, agreement on ordinal attributes, invalid-output rates and unsupported inference rates. Model selection should balance extraction quality against runtime and local hardware limits.

Processed records can be stored in JSONL for inspection and Parquet for efficient experimentation. Cached outputs prevent repeated inference over unchanged inputs; raw data, generated artifacts and source code should remain separate.

## 7. Machine learning methodology

### Learning under incomplete information

Let `y` denote grape variety, and let `E_t` denote the set of sensory clues revealed up to round `t`.

The model estimates a probability distribution:

```text
P(y | E_t),  t = 1, ..., 6
```

For every round, the model predicts the highest-probability eligible variety and retains the full distribution for evaluation. Unrevealed features must not be accessed at inference time.

### Probabilistic baseline

A Naive Bayes-style model is a natural starting point because it can combine evidence incrementally:

```text
P(y | E_t) ∝ P(y) × ∏ P(e_i | y), for observed clues e_i
```

Class priors and feature likelihoods are estimated using training data only. Smoothing should prevent unseen observations from producing zero likelihoods, and computations should be performed in log space for numerical stability.

Ordinal, categorical and multi-valued attributes may require different likelihood formulations. Missing attributes should be marginalised or omitted under the model's assumptions, not encoded as negative evidence. The conditional independence assumption is a simplification: acidity, body and alcohol may be correlated, as may related aroma descriptors.

Repeated or hierarchical clues need particular care to avoid artificially inflated confidence. A clue revealing a narrower descriptor should refine earlier information, rather than multiply overlapping likelihoods as though they were independent.

### Comparative baselines

| Model | Purpose |
| --- | --- |
| Uniform random | Sanity-check reference |
| Majority class / empirical class prior | Measures the value of guessing from class frequency alone |
| Naive Bayes-style classifier | Interpretable probabilistic updating from observed clues |
| Logistic regression | Discriminative baseline using consistently masked feature representations |

Logistic regression should be trained on partial-information examples or otherwise explicitly account for missingness, rather than be trained exclusively on full profiles and evaluated on a different input distribution without acknowledging that difference.

More complex models are optional and should be justified by improvements over these baselines. The language model used for extraction is not given unrestricted access to the original review during gameplay and is not the default game opponent.

## 8. Puzzle construction and clue ordering

A puzzle is constructed from a validated sensory record with enough supported information for six meaningful clues. Reviews that lack sufficient evidence should be excluded or handled under a separately defined game mode; the system must not invent missing tasting characteristics to fill the sequence.

The initial approach can use a simple coarse-to-specific heuristic, followed by experiments with information-theoretic ordering.

For a candidate clue `c`, a useful measure is the expected reduction in entropy:

```text
IG(c | E) = H(Y | E) - E_v[H(Y | E, c = v)]
```

Here, `v` ranges over possible values of the candidate feature. For an already observed clue value, the realised entropy change can also be measured, and may be negative if the clue increases uncertainty.

The aim of ordering is to create an enjoyable progression from relatively broad to more informative clues, not necessarily to maximise information gain at the earliest possible round. Random ordering, heuristic ordering and model-based ordering can be compared on identical held-out puzzles.

Clue selection can itself leak information if the ordering policy depends on the hidden answer or on unrevealed attributes. Candidate ordering policies should therefore be documented, trained or tuned without test-set access, and evaluated for selection bias. If an ordering policy uses the full profile to construct a puzzle, its effects on inference and difficulty must be treated as part of the experimental design.

## 9. Evaluation

Evaluation is intended to cover the complete pipeline, from extraction fidelity to classification under partial information and ultimately gameplay quality.

| Metric | Question answered |
| --- | --- |
| Top-1 accuracy by round | How often is the current prediction correct? |
| Top-k accuracy | Is the correct variety among the most plausible candidates? |
| Macro F1 and per-class recall | Does the model work beyond the most frequent varieties? |
| Log loss and multiclass Brier score | Are probability estimates useful and calibrated? |
| Entropy by round | How does uncertainty change as clues arrive? |
| First correct guess / solve rate | How quickly is a puzzle solved within six clues? |
| Extraction fidelity and failure rate | Are the clues grounded in the original review? |
| Runtime | Is local extraction and prediction practical? |

All models and ordering policies should use comparable partitions and eligible puzzles. Report per-round metrics, class distribution, sample sizes and the fraction of reviews excluded by puzzle eligibility. Where useful, compare paired outcomes using bootstrap confidence intervals over puzzles or an appropriate paired test; repeated rounds from the same puzzle should not be treated as independent observations.

Human performance is a future empirical evaluation, contingent on collecting voluntary gameplay data. Until then, no human-versus-machine superiority claims should be made.

## 10. Proposed system architecture

```mermaid
flowchart TD
    A[Wine review dataset] --> B[Cleaning and leakage checks]
    B --> C[Split and label mapping]
    B --> D[Local LLM sensory extraction]
    V[Controlled sensory vocabulary] --> D
    D --> E[Schema validation and provenance]
    E --> F[Versioned sensory records]
    C --> F
    F --> G[Training and validation records]
    F --> H[Held-out puzzle records]
    G --> I[Probabilistic and baseline models]
    I --> J[Offline evaluation]
    H --> K[Puzzle construction]
    K --> J
    K --> L[Game engine]
    I --> M[Partial-information inference]
    L --> M
    L --> N[CLI / web interface]
    M --> L
```

The offline pipeline is responsible for extraction, dataset preparation, model training and puzzle generation. The game layer consumes prepared artifacts and supplies only the currently revealed evidence to the inference layer. This keeps expensive language model inference outside the gameplay loop and makes the game easier to reproduce and test.

A lightweight backend API may be introduced once the core game works. It should maintain round state and validate guesses while avoiding exposure of hidden clues or answers to the frontend before their intended reveal.

## 11. Proposed repository structure

```text
blindle/
├── README.md
├── pyproject.toml              # Planned package and dependency configuration
├── .gitignore
├── data/
│   ├── raw/                    # Original dataset (local, not committed)
│   ├── interim/                # Cleaned text and extraction intermediates
│   └── processed/              # Validated sensory records and splits
├── notebooks/                  # EDA and experimental analysis
├── prompts/                    # Versioned extraction instructions
├── src/
│   └── blindle/
│       ├── schemas/            # Sensory records and validation
│       ├── extraction/         # Local LLM integration and normalisation
│       ├── preprocessing/      # Cleaning, leakage checks and dataset splits
│       ├── features/           # Vocabulary and feature representation
│       ├── models/             # Probabilistic and discriminative classifiers
│       ├── evaluation/         # Metrics and experimental comparisons
│       ├── puzzles/            # Puzzle construction and clue ordering
│       └── game/               # Round state, guesses and scoring
├── models/                     # Generated model artifacts
├── puzzles/                    # Prepared puzzle artifacts
├── tests/                      # Unit and integration tests
└── app/                        # Planned backend and game interface
```

This tree is a proposed organisation, not an inventory of verified files. The implementation should remain lightweight; modules can begin as individual files and be expanded only when needed.

## 12. Proposed technology stack

| Technology | Role |
| --- | --- |
| Python | Data pipeline, ML experiments and game logic |
| pandas / NumPy | Data manipulation and numerical computation |
| Pydantic or equivalent | Structured output and schema validation |
| Ollama or another local inference runtime | Local language model extraction |
| scikit-learn | Baseline classifiers and evaluation |
| JSONL / Parquet | Versioned structured records and datasets |
| Jupyter | Exploratory analysis and visualisation |
| pytest | Automated testing |
| Lightweight Python API and web frontend | Interactive game delivery, after the CLI prototype |
| Git / GitHub | Version control and project documentation |

Exact model weights, framework choices, dependency versions and API/frontend libraries remain to be selected. All mandatory components should have a free, local execution path.

## 13. Development and reproducibility

The intended workflow is:

1. Obtain the source dataset and place it under `data/raw/`.
2. Inspect class frequencies, review coverage and potential leakage.
3. Define the controlled vocabulary and versioned schema.
4. Annotate a small reference set and test extraction locally.
5. Generate, validate and cache the pilot dataset.
6. Construct reproducible data partitions, train baseline models and evaluate masked inputs.
7. Generate held-out six-clue puzzles and compare ordering strategies.
8. Build the CLI game, then expose the game engine through a minimal interface.

The repository should record random seeds, dataset fingerprints, split identifiers, feature mappings, model configurations, prompt versions and evaluation results. Large datasets, credentials and generated model weights should not be committed by default.

Priority automated tests include schema validation, missing-value handling, probability normalisation, consistent train/inference feature encoding, duplicate-safe partitions, six-clue puzzle validity and the prevention of hidden-information access during a round.

Installation commands and runnable entry points will be documented once the package layout and dependency manifest are implemented and verified. There is currently no verified installation or launch command to provide.

## 14. Roadmap

- [x] Define the Blindle concept and initial game scope.
- [x] Identify the initial review dataset and proposed ML approach.
- [ ] Finalise the sensory vocabulary, ontology attribution and extraction schema.
- [ ] Complete exploratory analysis and select eligible grape varieties.
- [ ] Create a manually annotated reference dataset.
- [ ] Implement and validate the local extraction pipeline on a pilot sample.
- [ ] Establish reproducible data splits and baseline classifiers.
- [ ] Evaluate predictions across all six clue stages.
- [ ] Implement puzzle construction and compare clue-ordering policies.
- [ ] Build a playable CLI prototype.
- [ ] Add a lightweight web interface and end-of-game model explanation.
- [ ] Document benchmark results, limitations and reproducible usage.

Potential extensions include region or style prediction, support for blends, improved probability calibration, richer sensory hierarchies and difficulty adjustment. These are explicitly outside the initial MVP.

## 15. Limitations

Blindle models descriptions of wine, not physical sensory measurements. Wine reviews are subjective, selective and influenced by critic vocabulary, geography, winemaking style and editorial conventions. Different wines may share nearly identical sensory characteristics, and some recorded varieties may be impossible to distinguish from the available evidence alone.

The dataset is not a balanced or representative sample of all wines. Local language models may introduce extraction errors, and ontology mappings may collapse meaningful distinctions. Correlated clues can produce overconfident probabilistic predictions. These limitations should be investigated and reported rather than obscured by a single aggregate accuracy score.

No experimental metrics, deployed application or validated human-versus-machine results are claimed at this stage.

## Acknowledgements and licensing

The intended dataset originates from Wine Enthusiast reviews distributed through the Kaggle Wine Reviews dataset. Any third-party ontology, pretrained language model or sensory vocabulary used in the implementation should receive explicit attribution, with its version and applicable licence recorded.

The repository's own software licence is to be selected by the project author. Third-party data and model terms remain separate from the project's software licence.

---

Blindle is a personal project at the intersection of wine, sensory perception and machine learning. Its objective is to turn a genuinely ambiguous classification problem into a small, reproducible and engaging game, with particular attention to what a model knows, what it does not know, and how its predictions evolve as new evidence is revealed.
