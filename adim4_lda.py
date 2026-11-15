# -*- coding: utf-8 -*-

"""
===============================================================================
STEP 4 — LDA TOPIC MODELING AND FINAL TOPIC-NUMBER SELECTION
===============================================================================

THESIS:
Bankacılık Sektöründe Çevrimiçi Müşteri Şikayetlerinin Metin Madenciliği
ve Makine Öğrenmesi Teknikleri ile İncelenmesi:
Kuveyt Türk, VakıfBank ve İş Bankası Üzerine Karşılaştırmalı Bir Araştırma

ANALYSIS PERIOD:
01 January 2026 – 31 August 2026

===============================================================================
WHAT DOES STEP 4 DO?
===============================================================================

Step 3 converted each complaint into controlled and interpretable banking
concepts.

Example:

Raw complaint (full_text):
    "Kredi kartımdan yıllık üyelik ücreti kesildi ve iadesini istiyorum."

Step 3 LDA representation:
    ["kredi_kartı", "kart_aidatı", "aidat_iadesi"]

Step 4 uses these controlled concepts for LDA topic modeling.

IMPORTANT:

    full_text
        -> retained for interpretation and representative complaint review
        -> NOT directly used to train LDA

    lda_concepts
        -> USED to train LDA

    resolution
        -> NOT used to train LDA
        -> used only after topic assignment for descriptive comparison


===============================================================================
WHY IS STEP 4 DONE?
===============================================================================

The purpose is to discover latent complaint structures separately for:

    1. VakıfBank
    2. İş Bankası
    3. Kuveyt Türk

A separate LDA model is fitted for every bank.

Therefore:

    İş Bankası Topic 1

does NOT automatically mean the same thing as:

    VakıfBank Topic 1

Topic numbers are arbitrary model identifiers.


===============================================================================
HOW IS THE NUMBER OF TOPICS (K) SELECTED?
===============================================================================

Candidate values:

    K = 2, 3, 4, 5, 6, 7, 8

For EVERY candidate K, the SAME calculations are performed:

    1. c_v coherence
    2. topic stability
    3. topic diversity
    4. minimum topic prevalence
    5. maximum topic prevalence

The previous weighted composite score:

    40% coherence
    30% stability
    20% diversity
    10% prevalence

is NOT used to automatically choose the final K.

Why?

Because these weights are researcher-defined and do not constitute a
statistical proof that one K is the "true" number of topics.


===============================================================================
NEW FINAL-K SELECTION PROCEDURE
===============================================================================

The final topic number is selected in TWO stages.

STAGE A — QUANTITATIVE SCREENING
--------------------------------

All candidate K values are compared using:

    coherence
    stability
    diversity
    topic prevalence

A candidate is considered "dominated" if another candidate is at least as
good on ALL four selection criteria and strictly better on at least one.

The non-dominated solutions form the PARETO candidate set.

This prevents arbitrary weights from deciding the final K.


STAGE B — SEMANTIC INTERPRETATION
---------------------------------

For the quantitative candidates, the researcher compares:

    - top concepts,
    - representative complaints,
    - topic prevalence,
    - semantic separation,
    - redundancy,
    - interpretability.

The final K is then selected from these candidates.

Therefore:

    quantitative diagnostics
                +
    semantic interpretability
                =
    final topic-number decision


===============================================================================
IMPORTANT — FINAL K IS A RESEARCH DECISION
===============================================================================

The script does NOT claim:

    "K = X is statistically proven to be the true topic number."

Instead, the defensible thesis wording is:

    "Candidate topic solutions were evaluated using c_v coherence,
     topic stability, topic diversity and topic prevalence. Non-dominated
     candidate solutions were subsequently compared using their top concepts,
     representative complaints and semantic interpretability before the final
     topic solution was selected."


===============================================================================
HOW TO SET FINAL K
===============================================================================

At the top of this script there is:

    FINAL_K_BY_BANK

Initially use:

    FINAL_K_BY_BANK = {
        "VakıfBank": None,
        "İş Bankası": None,
        "Kuveyt Türk": None,
    }

Run the script once.

Then inspect:

    step4_k_diagnostics.csv
    step4_k_candidate_comparison.csv
    step4_candidate_topic_concepts.csv
    step4_candidate_representative_complaints.csv

After deciding the final K, enter it manually.

Example ONLY:

    FINAL_K_BY_BANK = {
        "VakıfBank": 3,
        "İş Bankası": 3,
        "Kuveyt Türk": 4,
    }

Then run Step 4 again.

The final-model outputs and final charts will then be generated.


===============================================================================
HOW TO READ FINAL TOPIC RESULTS
===============================================================================

After final K is selected, each complaint receives a probability for every
topic.

Example for K = 3:

    Complaint A:

        Topic 1 = 0.10
        Topic 2 = 0.75
        Topic 3 = 0.15

Dominant topic:

    Topic 2

because:

    0.75 = max(0.10, 0.75, 0.15)

Mathematically:

    DominantTopic(d) = argmax_k P(Topic_k | document_d)


Topic prevalence is then calculated as:

    Number of complaints whose dominant topic is Topic k
    ----------------------------------------------------- × 100
              Total valid complaints


Example:

    Topic 1 = 1,200 complaints
    Total   = 6,000 complaints

    Topic 1 prevalence
        = 1,200 / 6,000 × 100
        = 20%


This means:

    "Topic 1 was the dominant topic for 20% of valid complaints."

It does NOT mean:

    "20% of all words belong to Topic 1."


===============================================================================
NO HYPOTHESIS TESTING IN STEP 4
===============================================================================

Step 4 is topic discovery and descriptive interpretation.

No:

    p-values
    chi-square significance conclusions
    supported/rejected hypotheses

are produced here.

Formal inferential analysis remains in Step 6.

===============================================================================
"""


# =============================================================================
# 1. IMPORT LIBRARIES
# =============================================================================

from pathlib import Path
import ast
import json
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.models.coherencemodel import CoherenceModel

from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")


# =============================================================================
# 2. CONFIGURATION
# =============================================================================

INPUT_FILE = Path(
    "results/step3/step3_lda_dataset.csv"
)

RESULTS_DIR = Path(
    "results/step4"
)

CHARTS_DIR = RESULTS_DIR / "charts"
MODELS_DIR = RESULTS_DIR / "models"
CANDIDATE_MODELS_DIR = MODELS_DIR / "candidate_models"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHARTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CANDIDATE_MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


BANK_ORDER = [
    "VakıfBank",
    "İş Bankası",
    "Kuveyt Türk",
]


RESOLUTION_ORDER = [
    "Çözülmedi",
    "Çözüldü",
]


# -----------------------------------------------------------------------------
# Candidate topic numbers
# -----------------------------------------------------------------------------

K_VALUES = list(
    range(2, 9)
)


# -----------------------------------------------------------------------------
# Random seeds used for stability calculation
# -----------------------------------------------------------------------------

STABILITY_SEEDS = [
    42,
    52,
    62,
]


FINAL_RANDOM_STATE = 42

TOP_N_CONCEPTS = 10

LDA_PASSES = 20
LDA_ITERATIONS = 300

MIN_TOPIC_PREVALENCE_PERCENT = 3.0

N_REPRESENTATIVE_COMPLAINTS = 5


# =============================================================================
# 3. FINAL K — RESEARCHER DECISION
# =============================================================================
#
# FIRST RUN:
#
# Keep all values as None.
#
# The script will calculate all candidate models and create the comparison
# files.
#
# SECOND RUN:
#
# After reviewing the quantitative + semantic results, replace None with
# the selected final K.
#
# EXAMPLE ONLY:
#
# FINAL_K_BY_BANK = {
#     "VakıfBank": 3,
#     "İş Bankası": 3,
#     "Kuveyt Türk": 4,
# }
#
# Do NOT copy the example without examining the actual results.
# =============================================================================

FINAL_K_BY_BANK = {

    "VakıfBank": None,

    "İş Bankası": None,

    "Kuveyt Türk": None,
}


# =============================================================================
# 4. SAFE FILE NAME
# =============================================================================

def safe_filename(text):

    replacements = {

        "ı": "i",
        "İ": "i",

        "ş": "s",
        "Ş": "s",

        "ğ": "g",
        "Ğ": "g",

        "ü": "u",
        "Ü": "u",

        "ö": "o",
        "Ö": "o",

        "ç": "c",
        "Ç": "c",
    }


    text = str(text)


    for old, new in replacements.items():

        text = text.replace(
            old,
            new
        )


    text = text.lower()


    text = re.sub(

        r"[^a-z0-9]+",

        "_",

        text
    )


    return text.strip("_")


# =============================================================================
# 5. PARSE STEP 3 LDA CONCEPTS
# =============================================================================

def parse_concepts(value):

    if pd.isna(value):

        return []


    if isinstance(
        value,
        list
    ):

        return value


    value = str(value).strip()


    if not value:

        return []


    # -------------------------------------------------------------------------
    # Try JSON
    # -------------------------------------------------------------------------

    try:

        parsed = json.loads(
            value
        )


        if isinstance(
            parsed,
            list
        ):

            return [

                str(x).strip()

                for x in parsed

                if str(x).strip()
            ]

    except Exception:

        pass


    # -------------------------------------------------------------------------
    # Try Python-list representation
    # -------------------------------------------------------------------------

    try:

        parsed = ast.literal_eval(
            value
        )


        if isinstance(
            parsed,
            list
        ):

            return [

                str(x).strip()

                for x in parsed

                if str(x).strip()
            ]

    except Exception:

        pass


    # -------------------------------------------------------------------------
    # Final fallback
    # -------------------------------------------------------------------------

    return [

        x.strip()

        for x in value.split()

        if x.strip()
    ]


# =============================================================================
# 6. FIT LDA MODEL
# =============================================================================

def fit_lda_model(
    corpus,
    dictionary,
    k,
    random_state
):

    model = LdaModel(

        corpus=corpus,

        id2word=dictionary,

        num_topics=k,

        random_state=random_state,

        chunksize=2000,

        passes=LDA_PASSES,

        iterations=LDA_ITERATIONS,

        alpha="auto",

        eta="auto",

        eval_every=None,

        minimum_probability=0.0,

        per_word_topics=False
    )


    return model


# =============================================================================
# 7. CALCULATE C_V COHERENCE
# =============================================================================

def calculate_coherence(
    model,
    texts,
    dictionary
):

    """
    c_v coherence evaluates how semantically coherent the important concepts
    within the topics are.

    Higher values generally indicate more internally coherent topics.

    IMPORTANT:
    It is used comparatively across candidate K values rather than as a
    universal pass/fail threshold.
    """


    coherence_model = CoherenceModel(

        model=model,

        texts=texts,

        dictionary=dictionary,

        coherence="c_v",

        topn=TOP_N_CONCEPTS,

        processes=1
    )


    return float(
        coherence_model.get_coherence()
    )


# =============================================================================
# 8. CALCULATE TOPIC DIVERSITY
# =============================================================================

def calculate_topic_diversity(
    model,
    topn=10
):

    """
    Formula:

        Topic Diversity
        =
        Number of unique concepts across all topic top-N lists
        -------------------------------------------------------
                         K × N

    Example:

        K = 3
        Top concepts per topic = 10

        Total positions = 30

        Unique concepts = 27

        Diversity = 27 / 30 = 0.90

    Higher values indicate less redundancy between topics.
    """


    all_concepts = []


    for topic_id in range(
        model.num_topics
    ):

        concepts = [

            word

            for word, weight

            in model.show_topic(
                topic_id,
                topn=topn
            )
        ]


        all_concepts.extend(
            concepts
        )


    if not all_concepts:

        return np.nan


    return (

        len(
            set(all_concepts)
        )

        /

        len(all_concepts)
    )


# =============================================================================
# 9. GET TOPIC SETS
# =============================================================================

def get_topic_sets(
    model,
    topn=10
):

    topic_sets = []


    for topic_id in range(
        model.num_topics
    ):

        concepts = set(

            word

            for word, weight

            in model.show_topic(
                topic_id,
                topn=topn
            )
        )


        topic_sets.append(
            concepts
        )


    return topic_sets


# =============================================================================
# 10. JACCARD SIMILARITY
# =============================================================================

def jaccard_similarity(
    set_a,
    set_b
):

    """
    Formula:

        J(A,B)
        =
        |A intersection B|
        ------------------
          |A union B|

    Range:
        0 to 1

    Higher values mean greater similarity.
    """


    union = (
        set_a | set_b
    )


    if not union:

        return 0.0


    intersection = (
        set_a & set_b
    )


    return (

        len(intersection)

        /

        len(union)
    )


# =============================================================================
# 11. COMPARE TWO LDA MODELS FOR STABILITY
# =============================================================================

def compare_topic_models(
    model_a,
    model_b,
    topn=10
):

    """
    Topic IDs are arbitrary.

    Therefore:

        Model A Topic 1

    is not automatically compared with:

        Model B Topic 1.

    First, Jaccard similarities are calculated between every possible pair
    of topics.

    Hungarian matching then identifies the optimal one-to-one alignment.

    The mean similarity of the matched topics is the stability score.
    """


    sets_a = get_topic_sets(
        model_a,
        topn
    )


    sets_b = get_topic_sets(
        model_b,
        topn
    )


    k = len(
        sets_a
    )


    similarity_matrix = np.zeros(
        (k, k)
    )


    for i in range(k):

        for j in range(k):

            similarity_matrix[
                i,
                j
            ] = jaccard_similarity(

                sets_a[i],

                sets_b[j]
            )


    row_ind, col_ind = (
        linear_sum_assignment(
            -similarity_matrix
        )
    )


    matched_scores = (

        similarity_matrix[
            row_ind,
            col_ind
        ]
    )


    return float(
        np.mean(
            matched_scores
        )
    )


# =============================================================================
# 12. DOCUMENT TOPIC PROBABILITIES
# =============================================================================

def get_document_topics(
    model,
    corpus
):

    rows = []


    for doc_position, bow in enumerate(
        corpus
    ):

        distribution = (
            model.get_document_topics(

                bow,

                minimum_probability=0.0
            )
        )


        probabilities = {

            topic_id:
                probability

            for topic_id, probability

            in distribution
        }


        dominant_topic = max(

            probabilities,

            key=probabilities.get
        )


        dominant_probability = (

            probabilities[
                dominant_topic
            ]
        )


        row = {

            "document_position":
                doc_position,

            "dominant_topic":
                dominant_topic + 1,

            "dominant_topic_probability":
                dominant_probability,
        }


        for topic_id in range(
            model.num_topics
        ):

            row[
                f"topic_{topic_id + 1}_probability"
            ] = probabilities.get(
                topic_id,
                0.0
            )


        rows.append(
            row
        )


    return pd.DataFrame(
        rows
    )


# =============================================================================
# 13. TOPIC PREVALENCE
# =============================================================================

def calculate_topic_prevalence(
    assignments,
    k
):

    """
    Topic prevalence is based on DOMINANT TOPIC assignment.

    Formula:

        complaints dominated by topic k
        -------------------------------- × 100
            all valid complaints
    """


    counts = (

        assignments[
            "dominant_topic"
        ]

        .value_counts()

        .reindex(
            range(
                1,
                k + 1
            ),
            fill_value=0
        )
    )


    total = len(
        assignments
    )


    if total == 0:

        percentages = (
            counts.astype(float)
        )

    else:

        percentages = (

            counts

            /

            total

            *

            100
        )


    return (
        counts,
        percentages
    )


# =============================================================================
# 14. EVALUATE ONE CANDIDATE K
# =============================================================================

def evaluate_k(
    texts,
    corpus,
    dictionary,
    k
):

    models = []

    coherence_values = []

    diversity_values = []

    min_prevalence_values = []

    max_prevalence_values = []


    # -------------------------------------------------------------------------
    # Multiple random seeds
    # -------------------------------------------------------------------------

    for seed in STABILITY_SEEDS:

        model = fit_lda_model(

            corpus=corpus,

            dictionary=dictionary,

            k=k,

            random_state=seed
        )


        models.append(
            model
        )


        # ---------------------------------------------------------------------
        # Coherence
        # ---------------------------------------------------------------------

        coherence = calculate_coherence(

            model=model,

            texts=texts,

            dictionary=dictionary
        )


        coherence_values.append(
            coherence
        )


        # ---------------------------------------------------------------------
        # Diversity
        # ---------------------------------------------------------------------

        diversity = calculate_topic_diversity(

            model=model,

            topn=TOP_N_CONCEPTS
        )


        diversity_values.append(
            diversity
        )


        # ---------------------------------------------------------------------
        # Topic prevalence
        # ---------------------------------------------------------------------

        assignments = get_document_topics(

            model=model,

            corpus=corpus
        )


        counts, prevalence = (
            calculate_topic_prevalence(

                assignments,

                k
            )
        )


        min_prevalence_values.append(
            prevalence.min()
        )


        max_prevalence_values.append(
            prevalence.max()
        )


    # -------------------------------------------------------------------------
    # Stability across random seeds
    # -------------------------------------------------------------------------

    stability_scores = []


    for i in range(
        len(models)
    ):

        for j in range(
            i + 1,
            len(models)
        ):

            stability_scores.append(

                compare_topic_models(

                    models[i],

                    models[j],

                    topn=TOP_N_CONCEPTS
                )
            )


    mean_stability = (

        np.mean(
            stability_scores
        )

        if stability_scores

        else np.nan
    )


    return {

        "k":
            k,

        "coherence_cv_mean":
            np.mean(
                coherence_values
            ),

        "coherence_cv_sd":
            (
                np.std(
                    coherence_values,
                    ddof=1
                )

                if len(
                    coherence_values
                ) > 1

                else 0.0
            ),

        "topic_diversity_mean":
            np.mean(
                diversity_values
            ),

        "topic_diversity_sd":
            (
                np.std(
                    diversity_values,
                    ddof=1
                )

                if len(
                    diversity_values
                ) > 1

                else 0.0
            ),

        "stability_mean_jaccard":
            mean_stability,

        "minimum_topic_prevalence_percent_mean":
            np.mean(
                min_prevalence_values
            ),

        "maximum_topic_prevalence_percent_mean":
            np.mean(
                max_prevalence_values
            ),
    }


# =============================================================================
# 15. IDENTIFY PARETO / NON-DOMINATED K VALUES
# =============================================================================

def identify_pareto_candidates(
    diagnostics
):

    """
    A candidate K is dominated when another K is:

        >= coherence
        >= stability
        >= diversity
        >= minimum topic prevalence

    AND strictly better on at least one of these metrics.

    This does NOT assign arbitrary weights.

    It simply removes candidates that are clearly inferior across all
    considered quantitative dimensions.
    """


    result = diagnostics.copy()


    metrics = [

        "coherence_cv_mean",

        "stability_mean_jaccard",

        "topic_diversity_mean",

        "minimum_topic_prevalence_percent_mean",
    ]


    pareto_flags = []


    for i in result.index:

        candidate = result.loc[
            i,
            metrics
        ].astype(float)


        dominated = False


        for j in result.index:

            if i == j:

                continue


            other = result.loc[
                j,
                metrics
            ].astype(float)


            at_least_as_good = (
                other >= candidate
            ).all()


            strictly_better = (
                other > candidate
            ).any()


            if (
                at_least_as_good
                and
                strictly_better
            ):

                dominated = True

                break


        pareto_flags.append(
            not dominated
        )


    result[
        "pareto_candidate"
    ] = pareto_flags


    result[
        "selection_status"
    ] = np.where(

        result[
            "pareto_candidate"
        ],

        "Quantitative candidate",

        "Dominated candidate"
    )


    return result


# =============================================================================
# 16. EXTRACT TOPIC CONCEPTS
# =============================================================================

def extract_topic_concepts(
    model,
    bank,
    k=None
):

    rows = []


    for topic_id in range(
        model.num_topics
    ):

        topic_concepts = (
            model.show_topic(

                topic_id,

                topn=TOP_N_CONCEPTS
            )
        )


        for rank, (
            concept,
            weight
        ) in enumerate(
            topic_concepts,
            start=1
        ):

            row = {

                "bank":
                    bank,

                "topic_id":
                    topic_id + 1,

                "rank":
                    rank,

                "concept":
                    concept,

                "weight":
                    float(weight),
            }


            if k is not None:

                row[
                    "k"
                ] = k


            rows.append(
                row
            )


    return pd.DataFrame(
        rows
    )


# =============================================================================
# 17. CREATE TOPIC SIGNATURES
# =============================================================================

def create_topic_signatures(
    topic_concepts_df,
    n=5
):

    rows = []


    grouping = [
        "bank"
    ]


    if "k" in topic_concepts_df.columns:

        grouping.append(
            "k"
        )


    grouping.append(
        "topic_id"
    )


    for keys, group in (
        topic_concepts_df.groupby(
            grouping
        )
    ):

        if not isinstance(
            keys,
            tuple
        ):

            keys = (
                keys,
            )


        key_dict = dict(
            zip(
                grouping,
                keys
            )
        )


        concepts = (

            group

            .sort_values(
                "rank"
            )

            .head(n)[
                "concept"
            ]

            .tolist()
        )


        signature = " | ".join(

            concept.replace(
                "_",
                " "
            )

            for concept

            in concepts
        )


        row = dict(
            key_dict
        )


        row[
            "topic_signature"
        ] = signature


        rows.append(
            row
        )


    return pd.DataFrame(
        rows
    )


# =============================================================================
# 18. ADD ORIGINAL DOCUMENT INFORMATION
# =============================================================================

def attach_document_information(
    assignments,
    bank_df,
    bank,
    signature_map=None
):

    output = (
        assignments.copy()
    )


    output[
        "bank"
    ] = bank


    for column in [

        "id",
        "date",
        "title",
        "full_text",
        "resolution",
        "lda_concepts",

    ]:

        if column in bank_df.columns:

            output[
                column
            ] = (
                bank_df[
                    column
                ]
                .values
            )


    if signature_map is not None:

        output[
            "topic_signature"
        ] = (

            output[
                "dominant_topic"
            ]

            .map(
                signature_map
            )
        )


    return output


# =============================================================================
# 19. CREATE REPRESENTATIVE COMPLAINTS
# =============================================================================

def create_representative_complaints(
    assignments,
    bank,
    k,
    signature_map
):

    rows = []


    for topic_id in range(
        1,
        k + 1
    ):

        subset = (

            assignments.loc[
                assignments[
                    "dominant_topic"
                ]
                ==
                topic_id
            ]

            .sort_values(
                "dominant_topic_probability",
                ascending=False
            )

            .head(
                N_REPRESENTATIVE_COMPLAINTS
            )
        )


        for rank, (
            index,
            row
        ) in enumerate(
            subset.iterrows(),
            start=1
        ):

            rows.append({

                "bank":
                    bank,

                "k":
                    k,

                "topic_id":
                    topic_id,

                "topic_signature":
                    signature_map.get(
                        topic_id,
                        ""
                    ),

                "representative_rank":
                    rank,

                "id":
                    row.get(
                        "id",
                        ""
                    ),

                "dominant_topic_probability":
                    row[
                        "dominant_topic_probability"
                    ],

                "resolution":
                    row.get(
                        "resolution",
                        ""
                    ),

                "full_text":
                    row.get(
                        "full_text",
                        ""
                    ),

                "lda_concepts":
                    row.get(
                        "lda_concepts",
                        ""
                    ),
            })


    return pd.DataFrame(
        rows
    )


# =============================================================================
# 20. READ STEP 3 DATA
# =============================================================================

print(
    "=" * 80
)

print(
    "STEP 4 — LDA TOPIC MODELING"
)

print(
    "=" * 80
)


if not INPUT_FILE.exists():

    raise FileNotFoundError(

        f"\nInput file not found:\n"
        f"{INPUT_FILE}\n"
    )


df = pd.read_csv(

    INPUT_FILE,

    encoding="utf-8-sig",

    low_memory=False
)


print(
    f"\nInput file: {INPUT_FILE}"
)

print(
    f"Rows before Step 4 validation: {len(df):,}"
)


# =============================================================================
# 21. VALIDATE REQUIRED COLUMNS
# =============================================================================

REQUIRED_COLUMNS = [

    "id",

    "bank",

    "full_text",

    "lda_concepts",

    "resolution",
]


missing_columns = [

    column

    for column in REQUIRED_COLUMNS

    if column not in df.columns
]


if missing_columns:

    raise ValueError(

        f"Missing required columns: "
        f"{missing_columns}"
    )


# =============================================================================
# 22. PARSE LDA CONCEPTS
# =============================================================================

df[
    "lda_concepts_parsed"
] = (

    df[
        "lda_concepts"
    ]

    .apply(
        parse_concepts
    )
)


df[
    "lda_concept_count_step4"
] = (

    df[
        "lda_concepts_parsed"
    ]

    .apply(len)
)


# At least two controlled concepts are required.
df = (

    df.loc[
        df[
            "lda_concept_count_step4"
        ]
        >=
        2
    ]

    .copy()

    .reset_index(
        drop=True
    )
)


print(
    f"Valid LDA documents: {len(df):,}"
)


# =============================================================================
# 23. OUTPUT CONTAINERS
# =============================================================================

all_diagnostics = []

all_candidate_concepts = []

all_candidate_signatures = []

all_candidate_representatives = []

all_candidate_prevalence = []


all_final_topic_concepts = []

all_final_signatures = []

all_final_assignments = []

all_final_prevalence = []

all_final_resolution = []

all_final_representatives = []

final_model_summary_rows = []


# =============================================================================
# 24. PROCESS EACH BANK
# =============================================================================

for bank in BANK_ORDER:

    print(
        "\n"
        +
        "=" * 80
    )

    print(
        f"BANK: {bank}"
    )

    print(
        "=" * 80
    )


    bank_df = (

        df.loc[
            df[
                "bank"
            ]
            ==
            bank
        ]

        .copy()

        .reset_index(
            drop=True
        )
    )


    if bank_df.empty:

        print(
            f"No data found for {bank}."
        )

        continue


    texts = (
        bank_df[
            "lda_concepts_parsed"
        ]
        .tolist()
    )


    print(
        f"Valid complaints: {len(texts):,}"
    )


    # =========================================================================
    # 24A. DICTIONARY
    # =========================================================================

    dictionary = Dictionary(
        texts
    )


    if len(dictionary) < 5:

        raise ValueError(

            f"{bank}: Too few concepts "
            f"for meaningful LDA."
        )


    corpus = [

        dictionary.doc2bow(
            text
        )

        for text in texts
    ]


    safe_bank = safe_filename(
        bank
    )


    dictionary.save(

        str(

            MODELS_DIR
            /
            f"{safe_bank}_dictionary.dict"
        )
    )


    print(
        f"Unique concepts: {len(dictionary):,}"
    )


    # =========================================================================
    # 24B. CALCULATE ALL K DIAGNOSTICS
    # =========================================================================

    diagnostic_rows = []


    for k in K_VALUES:

        if (
            k >= len(dictionary)
            or
            k >= len(texts)
        ):

            continue


        print(
            f"Evaluating K={k}..."
        )


        result = evaluate_k(

            texts=texts,

            corpus=corpus,

            dictionary=dictionary,

            k=k
        )


        result[
            "bank"
        ] = bank


        diagnostic_rows.append(
            result
        )


    bank_diagnostics = pd.DataFrame(
        diagnostic_rows
    )


    # =========================================================================
    # 24C. IDENTIFY NON-DOMINATED QUANTITATIVE CANDIDATES
    # =========================================================================

    bank_diagnostics = (
        identify_pareto_candidates(
            bank_diagnostics
        )
    )


    all_diagnostics.append(
        bank_diagnostics
    )


    pareto_k_values = (

        bank_diagnostics.loc[
            bank_diagnostics[
                "pareto_candidate"
            ],
            "k"
        ]

        .astype(int)

        .tolist()
    )


    print(
        "\nQuantitative candidate K values:"
    )

    print(
        pareto_k_values
    )


    # =========================================================================
    # 24D. BUILD MODELS FOR ALL PARETO CANDIDATES
    # =========================================================================
    #
    # These models are generated specifically so that the researcher can
    # compare their actual semantic results before selecting final K.
    # =========================================================================

    for candidate_k in pareto_k_values:

        candidate_model = fit_lda_model(

            corpus=corpus,

            dictionary=dictionary,

            k=candidate_k,

            random_state=FINAL_RANDOM_STATE
        )


        candidate_model.save(

            str(

                CANDIDATE_MODELS_DIR

                /

                (
                    f"{safe_bank}"
                    f"_k{candidate_k}"
                    f"_lda.model"
                )
            )
        )


        # ---------------------------------------------------------------------
        # Candidate topic concepts
        # ---------------------------------------------------------------------

        candidate_concepts = (
            extract_topic_concepts(

                model=candidate_model,

                bank=bank,

                k=candidate_k
            )
        )


        all_candidate_concepts.append(
            candidate_concepts
        )


        candidate_signatures = (
            create_topic_signatures(

                candidate_concepts,

                n=5
            )
        )


        all_candidate_signatures.append(
            candidate_signatures
        )


        signature_map = dict(

            zip(

                candidate_signatures[
                    "topic_id"
                ],

                candidate_signatures[
                    "topic_signature"
                ]
            )
        )


        # ---------------------------------------------------------------------
        # Candidate document assignments
        # ---------------------------------------------------------------------

        candidate_assignments = (
            get_document_topics(

                candidate_model,

                corpus
            )
        )


        candidate_assignments = (
            attach_document_information(

                candidate_assignments,

                bank_df,

                bank,

                signature_map
            )
        )


        # ---------------------------------------------------------------------
        # Candidate prevalence
        # ---------------------------------------------------------------------

        (
            counts,
            percentages
        ) = calculate_topic_prevalence(

            candidate_assignments,

            candidate_k
        )


        prevalence_rows = []


        for topic_id in range(
            1,
            candidate_k + 1
        ):

            prevalence_rows.append({

                "bank":
                    bank,

                "k":
                    candidate_k,

                "topic_id":
                    topic_id,

                "topic_signature":
                    signature_map.get(
                        topic_id,
                        ""
                    ),

                "dominant_complaint_n":
                    int(
                        counts.loc[
                            topic_id
                        ]
                    ),

                "dominant_complaint_percent":
                    float(
                        percentages.loc[
                            topic_id
                        ]
                    ),

                "small_topic_warning":
                    (
                        float(
                            percentages.loc[
                                topic_id
                            ]
                        )
                        <
                        MIN_TOPIC_PREVALENCE_PERCENT
                    ),
            })


        all_candidate_prevalence.append(

            pd.DataFrame(
                prevalence_rows
            )
        )


        # ---------------------------------------------------------------------
        # Candidate representative complaints
        # ---------------------------------------------------------------------

        candidate_representatives = (
            create_representative_complaints(

                candidate_assignments,

                bank,

                candidate_k,

                signature_map
            )
        )


        all_candidate_representatives.append(
            candidate_representatives
        )


    # =========================================================================
    # 24E. CHECK WHETHER RESEARCHER HAS SELECTED FINAL K
    # =========================================================================

    final_k = FINAL_K_BY_BANK.get(
        bank
    )


    if final_k is None:

        print(
            f"\n{bank}: Final K has NOT yet been selected."
        )

        print(
            "Candidate-comparison outputs will be generated."
        )

        print(
            "Review them, set FINAL_K_BY_BANK, then run Step 4 again."
        )

        continue


    final_k = int(
        final_k
    )


    if final_k not in K_VALUES:

        raise ValueError(

            f"{bank}: Selected final K={final_k} "
            f"is outside K_VALUES={K_VALUES}."
        )


    # -------------------------------------------------------------------------
    # We allow the researcher to override Pareto screening if semantic evidence
    # strongly supports another K, but this is explicitly recorded.
    # -------------------------------------------------------------------------

    final_k_is_pareto = (
        final_k
        in
        pareto_k_values
    )


    if not final_k_is_pareto:

        print(
            "\nWARNING:"
        )

        print(
            f"{bank} final K={final_k} is not a Pareto candidate."
        )

        print(
            "If retained, the thesis should explicitly justify the semantic "
            "reason for this override."
        )


    # =========================================================================
    # 24F. FIT FINAL SELECTED MODEL
    # =========================================================================

    print(
        f"\nFINAL K SELECTED FOR {bank}: {final_k}"
    )


    final_model = fit_lda_model(

        corpus=corpus,

        dictionary=dictionary,

        k=final_k,

        random_state=FINAL_RANDOM_STATE
    )


    final_model.save(

        str(

            MODELS_DIR

            /

            f"{safe_bank}_final_lda.model"
        )
    )


    # =========================================================================
    # 24G. FINAL MODEL METRICS
    # =========================================================================

    final_coherence = calculate_coherence(

        final_model,

        texts,

        dictionary
    )


    final_diversity = (
        calculate_topic_diversity(

            final_model,

            TOP_N_CONCEPTS
        )
    )


    selected_diagnostic_row = (

        bank_diagnostics.loc[
            bank_diagnostics[
                "k"
            ]
            ==
            final_k
        ]

        .iloc[0]
    )


    final_stability = (
        selected_diagnostic_row[
            "stability_mean_jaccard"
        ]
    )


    # =========================================================================
    # 24H. FINAL TOPIC CONCEPTS
    # =========================================================================

    final_concepts = (
        extract_topic_concepts(

            final_model,

            bank,

            final_k
        )
    )


    all_final_topic_concepts.append(
        final_concepts
    )


    final_signatures = (
        create_topic_signatures(

            final_concepts,

            n=5
        )
    )


    all_final_signatures.append(
        final_signatures
    )


    signature_map = dict(

        zip(

            final_signatures[
                "topic_id"
            ],

            final_signatures[
                "topic_signature"
            ]
        )
    )


    # =========================================================================
    # 24I. FINAL DOCUMENT ASSIGNMENTS
    # =========================================================================

    assignments = (
        get_document_topics(

            final_model,

            corpus
        )
    )


    assignments = (
        attach_document_information(

            assignments,

            bank_df,

            bank,

            signature_map
        )
    )


    all_final_assignments.append(
        assignments
    )


    # =========================================================================
    # 24J. FINAL TOPIC PREVALENCE
    # =========================================================================

    (
        topic_counts,
        topic_percentages
    ) = calculate_topic_prevalence(

        assignments,

        final_k
    )


    prevalence_rows = []


    for topic_id in range(
        1,
        final_k + 1
    ):

        prevalence_rows.append({

            "bank":
                bank,

            "selected_k":
                final_k,

            "topic_id":
                topic_id,

            "topic_signature":
                signature_map.get(
                    topic_id,
                    ""
                ),

            "dominant_complaint_n":
                int(
                    topic_counts.loc[
                        topic_id
                    ]
                ),

            "dominant_complaint_percent":
                float(
                    topic_percentages.loc[
                        topic_id
                    ]
                ),

            "small_topic_warning":
                (
                    float(
                        topic_percentages.loc[
                            topic_id
                        ]
                    )
                    <
                    MIN_TOPIC_PREVALENCE_PERCENT
                ),
        })


    final_prevalence = pd.DataFrame(
        prevalence_rows
    )


    all_final_prevalence.append(
        final_prevalence
    )


    # =========================================================================
    # 24K. FINAL TOPIC × RESOLUTION
    # =========================================================================
    #
    # IMPORTANT:
    # Resolution was NOT used to train LDA.
    # This is descriptive post-model analysis.
    # =========================================================================

    valid_resolution = (

        assignments[
            "resolution"
        ]

        .isin(
            RESOLUTION_ORDER
        )
    )


    topic_resolution = (

        assignments.loc[
            valid_resolution
        ]

        .groupby(
            [
                "dominant_topic",
                "resolution"
            ],
            observed=False
        )

        .size()

        .reset_index(
            name="count"
        )
    )


    topic_resolution[
        "topic_total"
    ] = (

        topic_resolution

        .groupby(
            "dominant_topic"
        )[
            "count"
        ]

        .transform(
            "sum"
        )
    )


    topic_resolution[
        "percent_within_topic"
    ] = (

        topic_resolution[
            "count"
        ]

        /

        topic_resolution[
            "topic_total"
        ]

        *

        100
    )


    topic_resolution[
        "bank"
    ] = bank


    topic_resolution[
        "selected_k"
    ] = final_k


    topic_resolution[
        "topic_signature"
    ] = (

        topic_resolution[
            "dominant_topic"
        ]

        .map(
            signature_map
        )
    )


    topic_resolution.rename(

        columns={

            "dominant_topic":
                "topic_id"
        },

        inplace=True
    )


    all_final_resolution.append(
        topic_resolution
    )


    # =========================================================================
    # 24L. FINAL REPRESENTATIVE COMPLAINTS
    # =========================================================================

    representatives = (
        create_representative_complaints(

            assignments,

            bank,

            final_k,

            signature_map
        )
    )


    all_final_representatives.append(
        representatives
    )


    # =========================================================================
    # 24M. FINAL MODEL SUMMARY
    # =========================================================================

    final_model_summary_rows.append({

        "bank":
            bank,

        "n_valid_complaints":
            len(bank_df),

        "n_unique_concepts":
            len(dictionary),

        "selected_k":
            final_k,

        "selected_k_is_pareto_candidate":
            final_k_is_pareto,

        "final_coherence_cv":
            final_coherence,

        "final_stability_mean_jaccard":
            final_stability,

        "final_topic_diversity":
            final_diversity,

        "minimum_topic_prevalence_percent":
            float(
                topic_percentages.min()
            ),

        "maximum_topic_prevalence_percent":
            float(
                topic_percentages.max()
            ),
    })


    # =========================================================================
    # 24N. FINAL TOPICS — PRINT
    # =========================================================================

    print(
        "\nFINAL TOPIC STRUCTURE:"
    )


    for topic_id in range(
        1,
        final_k + 1
    ):

        print(

            f"\nTopic {topic_id}: "
            f"{signature_map.get(topic_id, '')}"
        )


        print(

            "Dominant complaints: "
            f"{topic_counts.loc[topic_id]:,}"
        )


        print(

            "Prevalence: "
            f"{topic_percentages.loc[topic_id]:.2f}%"
        )


    # =========================================================================
    # 24O. FINAL CHART — DOMINANT TOPIC DISTRIBUTION
    # =========================================================================

    chart_data = (
        final_prevalence
        .sort_values(
            "topic_id"
        )
    )


    labels = [

        (
            f"Topic {row.topic_id}\n"
            +
            row.topic_signature.replace(
                " | ",
                "\n"
            )
        )

        for row

        in chart_data.itertuples()
    ]


    fig, ax = plt.subplots(
        figsize=(12, 8)
    )


    bars = ax.bar(

        labels,

        chart_data[
            "dominant_complaint_percent"
        ]
    )


    ax.set_title(

        f"Dominant Topic Distribution — "
        f"{bank} — Final K={final_k}"
    )


    ax.set_xlabel(
        "Final LDA Topic"
    )


    ax.set_ylabel(
        "Percentage of Valid Complaints"
    )


    # Add percentages above bars
    for bar, value in zip(

        bars,

        chart_data[
            "dominant_complaint_percent"
        ]
    ):

        ax.text(

            bar.get_x()
            +
            bar.get_width() / 2,

            bar.get_height(),

            f"{value:.1f}%",

            ha="center",

            va="bottom"
        )


    plt.xticks(

        rotation=30,

        ha="right"
    )


    fig.tight_layout()


    fig.savefig(

        CHARTS_DIR

        /

        f"01_final_topic_distribution_{safe_bank}.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close(fig)


    # =========================================================================
    # 24P. FINAL CHART — TOPIC × RESOLUTION
    # =========================================================================

    pivot = (

        topic_resolution

        .pivot(

            index="topic_id",

            columns="resolution",

            values="percent_within_topic"
        )

        .fillna(0)

        .reindex(

            columns=RESOLUTION_ORDER,

            fill_value=0
        )
    )


    fig, ax = plt.subplots(
        figsize=(11, 7)
    )


    bottom = np.zeros(
        len(pivot)
    )


    for status in RESOLUTION_ORDER:

        values = (
            pivot[
                status
            ]
            .values
        )


        ax.bar(

            pivot.index.astype(str),

            values,

            bottom=bottom,

            label=status
        )


        bottom += values


    ax.set_title(

        f"Resolution Distribution Within Final LDA Topics — "
        f"{bank} — K={final_k}"
    )


    ax.set_xlabel(
        "Final LDA Topic"
    )


    ax.set_ylabel(
        "Percentage Within Topic"
    )


    ax.set_ylim(
        0,
        100
    )


    ax.legend()


    fig.tight_layout()


    fig.savefig(

        CHARTS_DIR

        /

        f"02_final_topic_resolution_{safe_bank}.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close(fig)


# =============================================================================
# 25. COMBINE K DIAGNOSTICS
# =============================================================================

diagnostics_df = pd.concat(

    all_diagnostics,

    ignore_index=True
)


diagnostics_df.to_csv(

    RESULTS_DIR
    /
    "step4_k_diagnostics.csv",

    index=False,

    encoding="utf-8-sig"
)


# =============================================================================
# 26. K-CANDIDATE COMPARISON TABLE
# =============================================================================

candidate_comparison = (

    diagnostics_df.loc[
        diagnostics_df[
            "pareto_candidate"
        ]
    ]

    .copy()

    .sort_values(
        [
            "bank",
            "k"
        ]
    )
)


candidate_comparison.to_csv(

    RESULTS_DIR
    /
    "step4_k_candidate_comparison.csv",

    index=False,

    encoding="utf-8-sig"
)


# =============================================================================
# 27. SAVE CANDIDATE SEMANTIC RESULTS
# =============================================================================

if all_candidate_concepts:

    candidate_concepts_df = pd.concat(

        all_candidate_concepts,

        ignore_index=True
    )


    candidate_concepts_df.to_csv(

        RESULTS_DIR
        /
        "step4_candidate_topic_concepts.csv",

        index=False,

        encoding="utf-8-sig"
    )


if all_candidate_signatures:

    candidate_signatures_df = pd.concat(

        all_candidate_signatures,

        ignore_index=True
    )


    candidate_signatures_df.to_csv(

        RESULTS_DIR
        /
        "step4_candidate_topic_signatures.csv",

        index=False,

        encoding="utf-8-sig"
    )


if all_candidate_prevalence:

    candidate_prevalence_df = pd.concat(

        all_candidate_prevalence,

        ignore_index=True
    )


    candidate_prevalence_df.to_csv(

        RESULTS_DIR
        /
        "step4_candidate_topic_prevalence.csv",

        index=False,

        encoding="utf-8-sig"
    )


if all_candidate_representatives:

    candidate_representatives_df = pd.concat(

        all_candidate_representatives,

        ignore_index=True
    )


    candidate_representatives_df.to_csv(

        RESULTS_DIR
        /
        "step4_candidate_representative_complaints.csv",

        index=False,

        encoding="utf-8-sig"
    )


# =============================================================================
# 28. SAVE FINAL RESULTS — ONLY IF FINAL K HAS BEEN SELECTED
# =============================================================================

if all_final_topic_concepts:

    final_topic_concepts_df = pd.concat(

        all_final_topic_concepts,

        ignore_index=True
    )


    final_topic_concepts_df.to_csv(

        RESULTS_DIR
        /
        "step4_final_topic_concepts.csv",

        index=False,

        encoding="utf-8-sig"
    )


if all_final_signatures:

    final_signatures_df = pd.concat(

        all_final_signatures,

        ignore_index=True
    )


    final_signatures_df.to_csv(

        RESULTS_DIR
        /
        "step4_final_topic_signatures.csv",

        index=False,

        encoding="utf-8-sig"
    )


if all_final_assignments:

    final_assignments_df = pd.concat(

        all_final_assignments,

        ignore_index=True
    )


    final_assignments_df.to_csv(

        RESULTS_DIR
        /
        "step4_final_document_topic_assignments.csv",

        index=False,

        encoding="utf-8-sig"
    )


if all_final_prevalence:

    final_prevalence_df = pd.concat(

        all_final_prevalence,

        ignore_index=True
    )


    final_prevalence_df.to_csv(

        RESULTS_DIR
        /
        "step4_final_topic_prevalence.csv",

        index=False,

        encoding="utf-8-sig"
    )


if all_final_resolution:

    final_resolution_df = pd.concat(

        all_final_resolution,

        ignore_index=True
    )


    final_resolution_df.to_csv(

        RESULTS_DIR
        /
        "step4_final_topic_by_resolution.csv",

        index=False,

        encoding="utf-8-sig"
    )


if all_final_representatives:

    final_representatives_df = pd.concat(

        all_final_representatives,

        ignore_index=True
    )


    final_representatives_df.to_csv(

        RESULTS_DIR
        /
        "step4_final_representative_complaints.csv",

        index=False,

        encoding="utf-8-sig"
    )


if final_model_summary_rows:

    final_model_summary_df = pd.DataFrame(
        final_model_summary_rows
    )


    final_model_summary_df.to_csv(

        RESULTS_DIR
        /
        "step4_final_model_summary.csv",

        index=False,

        encoding="utf-8-sig"
    )


# =============================================================================
# 29. K-DIAGNOSTIC CHARTS
# =============================================================================

for bank in BANK_ORDER:

    temp = (

        diagnostics_df.loc[
            diagnostics_df[
                "bank"
            ]
            ==
            bank
        ]

        .sort_values(
            "k"
        )
    )


    if temp.empty:

        continue


    safe_bank = safe_filename(
        bank
    )


    # -------------------------------------------------------------------------
    # CHART A — COHERENCE
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )


    ax.plot(

        temp["k"],

        temp[
            "coherence_cv_mean"
        ],

        marker="o"
    )


    ax.set_title(

        f"c_v Coherence by Number of Topics — {bank}"
    )


    ax.set_xlabel(
        "Number of Topics (K)"
    )


    ax.set_ylabel(
        "Mean c_v Coherence"
    )


    fig.tight_layout()


    fig.savefig(

        CHARTS_DIR
        /
        f"03_coherence_{safe_bank}.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close(fig)


    # -------------------------------------------------------------------------
    # CHART B — STABILITY
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )


    ax.plot(

        temp["k"],

        temp[
            "stability_mean_jaccard"
        ],

        marker="o"
    )


    ax.set_title(

        f"LDA Stability by Number of Topics — {bank}"
    )


    ax.set_xlabel(
        "Number of Topics (K)"
    )


    ax.set_ylabel(
        "Mean Matched Jaccard Similarity"
    )


    fig.tight_layout()


    fig.savefig(

        CHARTS_DIR
        /
        f"04_stability_{safe_bank}.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close(fig)


    # -------------------------------------------------------------------------
    # CHART C — TOPIC DIVERSITY
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )


    ax.plot(

        temp["k"],

        temp[
            "topic_diversity_mean"
        ],

        marker="o"
    )


    ax.set_title(

        f"Topic Diversity by Number of Topics — {bank}"
    )


    ax.set_xlabel(
        "Number of Topics (K)"
    )


    ax.set_ylabel(
        "Mean Topic Diversity"
    )


    fig.tight_layout()


    fig.savefig(

        CHARTS_DIR
        /
        f"05_diversity_{safe_bank}.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close(fig)


    # -------------------------------------------------------------------------
    # CHART D — MINIMUM TOPIC PREVALENCE
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )


    ax.plot(

        temp["k"],

        temp[
            "minimum_topic_prevalence_percent_mean"
        ],

        marker="o"
    )


    ax.axhline(

        MIN_TOPIC_PREVALENCE_PERCENT,

        linestyle="--"
    )


    ax.set_title(

        f"Minimum Topic Prevalence by Number of Topics — {bank}"
    )


    ax.set_xlabel(
        "Number of Topics (K)"
    )


    ax.set_ylabel(
        "Smallest Topic (% of Complaints)"
    )


    fig.tight_layout()


    fig.savefig(

        CHARTS_DIR
        /
        f"06_minimum_prevalence_{safe_bank}.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close(fig)


# =============================================================================
# 30. CREATE DETAILED STATISTICAL / GRAPH EXPLANATION FILE
# =============================================================================

explanations = [

    # -------------------------------------------------------------------------
    # COHERENCE
    # -------------------------------------------------------------------------

    {
        "output_or_metric":
            "c_v Coherence",

        "how_calculated":
            (
                "For every candidate K, an LDA model is fitted under several "
                "random seeds. For each run, c_v coherence evaluates the "
                "semantic co-occurrence consistency of the top concepts within "
                "the topics. The chart reports the mean coherence across the "
                "random-seed runs."
            ),

        "how_to_read":
            (
                "The x-axis is the number of topics K. The y-axis is mean c_v "
                "coherence. Higher values generally indicate that the concepts "
                "inside the topics form more semantically coherent groups."
            ),

        "what_it_means":
            (
                "A higher coherence value is evidence in favor of a more "
                "internally interpretable topic solution, but the highest "
                "coherence does not automatically determine final K."
            ),

        "important_limitation":
            (
                "Coherence should be compared relatively across candidate "
                "models from the same corpus. It is not treated as a universal "
                "pass/fail threshold."
            ),
    },


    # -------------------------------------------------------------------------
    # STABILITY
    # -------------------------------------------------------------------------

    {
        "output_or_metric":
            "Topic Stability",

        "how_calculated":
            (
                "The same K is fitted using multiple random seeds. The top "
                "concept sets of topics from different runs are compared using "
                "Jaccard similarity: |A intersection B| / |A union B|. Because "
                "topic numbers can switch between runs, Hungarian matching is "
                "first used to find the optimal one-to-one topic alignment. "
                "The mean matched Jaccard similarity becomes the stability "
                "score."
            ),

        "how_to_read":
            (
                "Higher values mean that similar topic structures reappear "
                "when the model is fitted again with different random seeds."
            ),

        "what_it_means":
            (
                "A high-stability solution is more reproducible. A low value "
                "means that the apparent topic structure changes considerably "
                "across LDA runs."
            ),

        "important_limitation":
            (
                "Stability measures reproducibility of top-concept structure; "
                "it does not by itself prove semantic usefulness."
            ),
    },


    # -------------------------------------------------------------------------
    # DIVERSITY
    # -------------------------------------------------------------------------

    {
        "output_or_metric":
            "Topic Diversity",

        "how_calculated":
            (
                "For every topic, the top N concepts are collected. Topic "
                "diversity = number of unique concepts across all top-concept "
                "positions / (K × N). Example: if K=3 and N=10, there are 30 "
                "positions. If 27 concepts are unique, diversity = 27/30 = "
                "0.90."
            ),

        "how_to_read":
            (
                "Values closer to 1 indicate that different topics use "
                "different top concepts. Lower values indicate increasing "
                "concept repetition between topics."
            ),

        "what_it_means":
            (
                "High diversity suggests good topic separation. Falling "
                "diversity as K increases can indicate that the model is "
                "splitting existing themes into redundant subtopics."
            ),

        "important_limitation":
            (
                "Different vocabulary does not automatically guarantee "
                "different semantic meaning, so representative complaints "
                "must also be reviewed."
            ),
    },


    # -------------------------------------------------------------------------
    # PREVALENCE
    # -------------------------------------------------------------------------

    {
        "output_or_metric":
            "Minimum Topic Prevalence",

        "how_calculated":
            (
                "Each complaint is assigned its dominant topic, defined as the "
                "topic with the highest posterior topic probability. The "
                "percentage of complaints assigned to each topic is calculated. "
                "The smallest of these percentages is the minimum topic "
                "prevalence for that model."
            ),

        "how_to_read":
            (
                "The chart shows how large the smallest topic is for each K. "
                "A very small percentage means that at least one topic contains "
                "only a small fraction of complaints."
            ),

        "what_it_means":
            (
                "Very small topics can represent a genuine niche complaint "
                "category, but they can also indicate over-fragmentation or an "
                "unstable topic solution."
            ),

        "important_limitation":
            (
                f"The {MIN_TOPIC_PREVALENCE_PERCENT:.1f}% line used here is a "
                "diagnostic warning threshold, not a formal statistical "
                "significance threshold."
            ),
    },


    # -------------------------------------------------------------------------
    # PARETO
    # -------------------------------------------------------------------------

    {
        "output_or_metric":
            "Pareto Candidate",

        "how_calculated":
            (
                "A K is marked as dominated when another K is at least as good "
                "in coherence, stability, diversity and minimum prevalence and "
                "strictly better in at least one. Non-dominated solutions form "
                "the quantitative candidate set."
            ),

        "how_to_read":
            (
                "Pareto candidates are the topic-number solutions that cannot "
                "be rejected simply because another candidate is better on all "
                "four quantitative dimensions."
            ),

        "what_it_means":
            (
                "These candidates proceed to semantic comparison using top "
                "concepts, representative complaints and prevalence."
            ),

        "important_limitation":
            (
                "Pareto screening narrows the candidate set; it does not "
                "automatically determine the final topic number."
            ),
    },


    # -------------------------------------------------------------------------
    # DOMINANT TOPIC
    # -------------------------------------------------------------------------

    {
        "output_or_metric":
            "Dominant Topic",

        "how_calculated":
            (
                "For each complaint, LDA estimates P(topic k | complaint) for "
                "every topic. The topic with the highest probability is "
                "selected as the dominant topic: argmax_k P(topic k | d)."
            ),

        "how_to_read":
            (
                "If a complaint has Topic 1=0.10, Topic 2=0.75 and Topic "
                "3=0.15, its dominant topic is Topic 2 with probability 0.75."
            ),

        "what_it_means":
            (
                "The dominant topic identifies the strongest latent topic for "
                "that complaint. It does not mean that the complaint belongs "
                "exclusively to that topic."
            ),

        "important_limitation":
            (
                "LDA is a mixed-membership model; complaints can contain "
                "non-zero probabilities for several topics."
            ),
    },


    # -------------------------------------------------------------------------
    # FINAL TOPIC DISTRIBUTION
    # -------------------------------------------------------------------------

    {
        "output_or_metric":
            "Final Dominant Topic Distribution Chart",

        "how_calculated":
            (
                "After final K is selected, the number of complaints for which "
                "each topic is dominant is divided by the total number of valid "
                "LDA complaints and multiplied by 100."
            ),

        "how_to_read":
            (
                "A bar of 35% for Topic 2 means that Topic 2 has the highest "
                "LDA probability for 35% of valid complaints."
            ),

        "what_it_means":
            (
                "The chart describes the prevalence of the final latent "
                "complaint topics within that bank."
            ),

        "important_limitation":
            (
                "35% does NOT mean that 35% of all words or concepts belong to "
                "Topic 2. It refers to complaints whose dominant topic is "
                "Topic 2."
            ),
    },


    # -------------------------------------------------------------------------
    # TOPIC × RESOLUTION
    # -------------------------------------------------------------------------

    {
        "output_or_metric":
            "Final Topic × Resolution Chart",

        "how_calculated":
            (
                "After LDA topic assignment, complaints within each dominant "
                "topic are grouped by resolution status. For each topic: "
                "resolution-status count / all complaints in that topic × 100."
            ),

        "how_to_read":
            (
                "If Topic 3 contains 1,000 complaints and 700 are Çözüldü, the "
                "resolved percentage for Topic 3 is 70%."
            ),

        "what_it_means":
            (
                "The chart descriptively shows whether resolution patterns "
                "appear different across the discovered complaint topics."
            ),

        "important_limitation":
            (
                "No statistical significance is inferred from this chart. "
                "Formal testing is reserved for Step 6."
            ),
    },
]


pd.DataFrame(
    explanations
).to_csv(

    RESULTS_DIR
    /
    "step4_statistics_and_chart_explanations.csv",

    index=False,

    encoding="utf-8-sig"
)


# =============================================================================
# 31. SAVE CONFIGURATION
# =============================================================================

config = {

    "step":
        4,

    "method":
        "Bank-specific LDA with multi-criterion topic-number evaluation",

    "input":
        str(INPUT_FILE),

    "lda_input":
        "lda_concepts",

    "candidate_k_values":
        K_VALUES,

    "stability_seeds":
        STABILITY_SEEDS,

    "final_random_state":
        FINAL_RANDOM_STATE,

    "top_n_concepts":
        TOP_N_CONCEPTS,

    "passes":
        LDA_PASSES,

    "iterations":
        LDA_ITERATIONS,

    "alpha":
        "auto",

    "eta":
        "auto",

    "k_selection_metrics": [

        "c_v coherence",

        "topic stability",

        "topic diversity",

        "minimum topic prevalence",

        "semantic interpretability",
    ],

    "automatic_weighted_composite_selection":
        False,

    "quantitative_candidate_method":
        "Pareto non-dominated screening",

    "final_selection_method":
        (
            "Quantitative diagnostics followed by semantic comparison "
            "of top concepts, representative complaints and topic prevalence"
        ),

    "final_k_by_bank":
        FINAL_K_BY_BANK,

    "resolution_used_in_lda_training":
        False,

    "hypothesis_testing":
        False,
}


with open(

    RESULTS_DIR
    /
    "step4_config.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        config,

        file,

        ensure_ascii=False,

        indent=4
    )


# =============================================================================
# 32. FINAL CONSOLE SUMMARY
# =============================================================================

print(
    "\n"
    +
    "=" * 80
)

print(
    "STEP 4 — QUANTITATIVE K SCREENING COMPLETED"
)

print(
    "=" * 80
)


for bank in BANK_ORDER:

    temp = (

        diagnostics_df.loc[
            diagnostics_df[
                "bank"
            ]
            ==
            bank
        ]

        .sort_values(
            "k"
        )
    )


    if temp.empty:

        continue


    candidates = (

        temp.loc[
            temp[
                "pareto_candidate"
            ],
            "k"
        ]

        .astype(int)

        .tolist()
    )


    print(
        f"\n{bank}"
    )


    print(
        f"Quantitative candidate K values: {candidates}"
    )


    selected = FINAL_K_BY_BANK.get(
        bank
    )


    if selected is None:

        print(
            "Final K: NOT YET SELECTED"
        )

    else:

        print(
            f"Final K: {selected}"
        )


# =============================================================================
# 33. NEXT ACTION
# =============================================================================

if any(

    FINAL_K_BY_BANK.get(
        bank
    )
    is None

    for bank in BANK_ORDER
):

    print(
        "\n"
        +
        "=" * 80
    )

    print(
        "FINAL K SELECTION IS REQUIRED"
    )

    print(
        "=" * 80
    )


    print(
        "\nReview the following files:"
    )


    print(
        "\n1. step4_k_candidate_comparison.csv"
    )

    print(
        "   -> quantitative comparison of candidate K values"
    )


    print(
        "\n2. step4_candidate_topic_signatures.csv"
    )

    print(
        "   -> top-concept signatures for candidate models"
    )


    print(
        "\n3. step4_candidate_topic_prevalence.csv"
    )

    print(
        "   -> topic-size balance for candidate models"
    )


    print(
        "\n4. step4_candidate_representative_complaints.csv"
    )

    print(
        "   -> actual complaints representing each candidate topic"
    )


    print(
        "\nThen set FINAL_K_BY_BANK at the beginning of this script "
        "and run Step 4 again."
    )


else:

    print(
        "\nAll final K values have been selected."
    )

    print(
        "Final LDA outputs and interpretation charts were generated."
    )


# =============================================================================
# YOU WOULD FIND THE RESULT IN THE FOLLOWING FILES:
#
# ---------------------------------------------------------------------------
# A. K SELECTION
# ---------------------------------------------------------------------------
#
# 1. results/step4/step4_k_diagnostics.csv
#
#    Contains ALL candidate K values and:
#       - mean c_v coherence
#       - coherence standard deviation
#       - mean topic stability
#       - mean topic diversity
#       - diversity standard deviation
#       - minimum topic prevalence
#       - maximum topic prevalence
#       - Pareto candidate status
#
#
# 2. results/step4/step4_k_candidate_comparison.csv
#
#    Contains the non-dominated quantitative candidate K values that should
#    receive semantic review before final K is selected.
#
#
# ---------------------------------------------------------------------------
# B. CANDIDATE SEMANTIC COMPARISON
# ---------------------------------------------------------------------------
#
# 3. results/step4/step4_candidate_topic_concepts.csv
#
#    Top concepts for every topic in every quantitative candidate model.
#
#
# 4. results/step4/step4_candidate_topic_signatures.csv
#
#    Five-concept summary/signature for each candidate topic.
#
#
# 5. results/step4/step4_candidate_topic_prevalence.csv
#
#    Complaint count and percentage for each candidate topic.
#
#
# 6. results/step4/step4_candidate_representative_complaints.csv
#
#    Highest-probability real complaints for every candidate topic.
#    This is especially important for semantic interpretation.
#
#
# ---------------------------------------------------------------------------
# C. FINAL MODEL — GENERATED AFTER FINAL_K_BY_BANK IS SET
# ---------------------------------------------------------------------------
#
# 7. results/step4/step4_final_model_summary.csv
#
#    Selected K and final diagnostic results for each bank.
#
#
# 8. results/step4/step4_final_topic_concepts.csv
#
#    Top weighted concepts of the selected final topics.
#
#
# 9. results/step4/step4_final_topic_signatures.csv
#
#    Human-readable signatures for final topics.
#
#
# 10. results/step4/step4_final_document_topic_assignments.csv
#
#     Every complaint with:
#       - dominant topic
#       - dominant-topic probability
#       - probability for every topic
#
#
# 11. results/step4/step4_final_topic_prevalence.csv
#
#     Number and percentage of complaints dominated by each final topic.
#
#
# 12. results/step4/step4_final_topic_by_resolution.csv
#
#     Descriptive Çözüldü / Çözülmedi distribution within final topics.
#
#
# 13. results/step4/step4_final_representative_complaints.csv
#
#     Representative complaints for final topics.
#
#
# ---------------------------------------------------------------------------
# D. EXPLANATIONS
# ---------------------------------------------------------------------------
#
# 14. results/step4/step4_statistics_and_chart_explanations.csv
#
#     Explains for every statistic/chart:
#       - how it is calculated
#       - how it should be read
#       - what it means
#       - important limitations
#
#
# 15. results/step4/step4_config.json
#
#     Records the methodological settings used in Step 4.
#
#
# ---------------------------------------------------------------------------
# E. CHARTS
# ---------------------------------------------------------------------------
#
# 16. results/step4/charts/03_coherence_[BANK].png
#
# 17. results/step4/charts/04_stability_[BANK].png
#
# 18. results/step4/charts/05_diversity_[BANK].png
#
# 19. results/step4/charts/06_minimum_prevalence_[BANK].png
#
#
# AFTER FINAL K IS SELECTED:
#
# 20. results/step4/charts/01_final_topic_distribution_[BANK].png
#
# 21. results/step4/charts/02_final_topic_resolution_[BANK].png
#
#
# ---------------------------------------------------------------------------
# F. MODELS
# ---------------------------------------------------------------------------
#
# 22. results/step4/models/candidate_models/
#     Candidate LDA models used for semantic comparison.
#
# 23. results/step4/models/[BANK]_final_lda.model
#     Final selected LDA model.
#
# 24. results/step4/models/[BANK]_dictionary.dict
#     Gensim concept dictionary.
#
# =============================================================================