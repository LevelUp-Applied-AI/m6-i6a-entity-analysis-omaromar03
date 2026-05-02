# Stretch 6A-S2 — Multilingual NER Comparison

## Comparison Table

| language   | model                  |   total_entities |   entity_density_per_100_words | entity_counts_by_type                         | example_entities                                                                             |
|:-----------|:-----------------------|-----------------:|-------------------------------:|:----------------------------------------------|:---------------------------------------------------------------------------------------------|
| ar         | HF_xlm_roberta_wikiann |               64 |                           6.88 | {'ORG': 33, 'LOC': 29, 'PER': 2}              | ['الهيئة الحكومية الدولية المعنية بتغير المناخ (ORG)', 'الأردن (LOC)', 'البنك الدولي (ORG)'] |
| ar         | spaCy_xx_ent_wiki_sm   |               20 |                           2.15 | {'PER': 9, 'MISC': 7, 'ORG': 2, 'LOC': 2}     | ['وأكد التقرير (PER)', 'وقّع الأردن (MISC)', 'وأكد وزير (PER)']                              |
| en         | HF_xlm_roberta_wikiann |               93 |                           7.62 | {'PER': 10, 'ORG': 55, 'LOC': 28}             | ['Antonio Guterres (PER)', 'COP (ORG)', 'Dubai (LOC)']                                       |
| en         | spaCy_xx_ent_wiki_sm   |               93 |                           7.62 | {'MISC': 15, 'PER': 12, 'ORG': 39, 'LOC': 27} | ['IPCC (MISC)', 'Sixth Assessment Report (MISC)', 'Celsius (PER)']                           |

## No Entity Rate

| language   | model                  |   texts_checked |   texts_with_no_entities |   no_entity_rate |
|:-----------|:-----------------------|----------------:|-------------------------:|-----------------:|
| en         | spaCy_xx_ent_wiki_sm   |              20 |                        0 |             0    |
| en         | HF_xlm_roberta_wikiann |              20 |                        0 |             0    |
| ar         | spaCy_xx_ent_wiki_sm   |              20 |                        5 |             0.25 |
| ar         | HF_xlm_roberta_wikiann |              20 |                        0 |             0    |

## Analysis

Arabic NER was harder than English NER in this dataset due to both linguistic structure and model limitations. For example, the spaCy multilingual model incorrectly labeled non-entity phrases such as "وأكد التقرير" as PER and "وقّع الأردن" as MISC, even though these are not actual named entities. In contrast, the English outputs were more accurate: entities such as "Antonio Guterres" were correctly labeled as PER and "Dubai" as LOC by the Hugging Face model. This demonstrates that Arabic entity boundaries are harder to detect, and models may confuse verbs or phrases with named entities due to the lack of capitalization and more complex morphology.

This difference is also reflected in the results: spaCy failed to detect any entities in 25% of Arabic texts, while the Hugging Face model detected entities in all Arabic samples. For bilingual NLP applications in the MENA region, this means an English-only pipeline is not sufficient. Real-world systems in Jordan and similar environments must support both Arabic and English, but also require additional validation for Arabic outputs. For example, a chatbot or document analysis system may correctly extract English organizations and locations while missing or misclassifying Arabic entities. This makes multilingual model comparison essential before deploying NER systems in production.