# Integration 6A — Entity Analysis Pipeline

This project builds a corpus-level Named Entity Recognition (NER) pipeline for climate articles. The pipeline loads multilingual climate articles, preprocesses the text safely, extracts entities from English articles using spaCy, computes entity statistics, creates a visualization, and generates a structured entity analysis report.

## Setup

pip install -r requirements.txt  
python -m spacy download en_core_web_sm

## How to Run

python entity_analysis.py

## What the Pipeline Does

The pipeline performs the following steps:

1. Loads the dataset from data/climate_articles.csv  
2. Adds a processed_text column using Unicode NFC normalization  
3. Keeps the original text for NER (no lowercasing or cleaning)  
4. Filters only English articles  
5. Runs spaCy NER (en_core_web_sm)  
6. Extracts entities into a structured DataFrame  
7. Computes top entities, label counts, co-occurrence pairs, and per-category breakdown  
8. Generates a visualization  
9. Generates a report  

## Results Summary

Total articles: 200  
English: 132  
Arabic: 68  

Categories:  
Adaptation: 61  
Science: 50  
Impact: 46  
Policy: 43  

Total extracted entities: 1202

## Entity Label Counts

DATE: 256  
ORG: 184  
GPE: 165  
CARDINAL: 138  
PERCENT: 103  
LOC: 93  
QUANTITY: 92  
MONEY: 63  
PERSON: 36  
NORP: 21  
ORDINAL: 9  
FAC: 9  
EVENT: 8  
TIME: 8  
WORK_OF_ART: 6  
PRODUCT: 6  
LAW: 5  

## Top Entities

2030 — DATE — 25  
2023 — DATE — 21  
Jordan — GPE — 16  
annually — DATE — 15  
annual — DATE — 10  
2050 — DATE — 10  
the Middle East — LOC — 9  
50% — PERCENT — 8  
2024 — DATE — 8  
2022 — DATE — 7  

## Co-occurrence Insights

Jordan + annually: 7  
2023 + 2030: 5  
2030 + Jordan: 5  
2030 + 50%: 4  
2030 + annually: 4  

These results show that the dataset strongly focuses on climate timelines (2030, 2023), regional context (Jordan, Middle East), and measurable targets.

## Category-Level Findings

Adaptation articles contain high counts of DATE, GPE, ORG, CARDINAL, and PERCENT entities. This indicates strong focus on timelines, regions, organizations, and measurable climate impacts.

## Visualization

Saved as: entity_distribution.png

## Generated Report

Saved as: entity_report.md

## Dashboard Recommendation

A useful feature would be an Entity Explorer dashboard that allows filtering by entity type, category, and co-occurrence. This helps researchers understand relationships between locations, organizations, and climate targets quickly.

## Files

entity_analysis.py  
entity_distribution.png  
entity_report.md  
data/climate_articles.csv  

## Submission

Branch: integration-6a-entity-analysis  
Open a PR to main and submit the PR link.