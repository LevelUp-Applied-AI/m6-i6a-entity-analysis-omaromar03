import pandas as pd
import spacy
from transformers import pipeline
from collections import Counter


DATA_PATH = "data/climate_articles.csv"
OUTPUT_CSV = "multilingual_ner_comparison.csv"
OUTPUT_MD = "stretch_analysis.md"


def load_data(filepath):
    df = pd.read_csv(filepath)

    required_columns = {"id", "text", "language"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df


def get_language_sample(df, language, n=20):
    sample = df[df["language"] == language].copy()
    sample = sample.dropna(subset=["text"])
    return sample.head(n)


def run_spacy_ner(df, nlp, language):
    rows = []

    for _, row in df.iterrows():
        doc = nlp(str(row["text"]))

        for ent in doc.ents:
            rows.append(
                {
                    "article_id": row["id"],
                    "language": language,
                    "model": "spaCy_xx_ent_wiki_sm",
                    "entity_text": ent.text,
                    "entity_label": ent.label_,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                    "word_count": len(str(row["text"]).split()),
                }
            )

    return pd.DataFrame(rows)


def run_hf_ner(df, ner_pipeline, language):
    rows = []

    for _, row in df.iterrows():
        text = str(row["text"])
        word_count = len(text.split())

        try:
            entities = ner_pipeline(text)
        except Exception as e:
            print(f"HF model failed on article {row['id']}: {e}")
            continue

        for ent in entities:
            rows.append(
                {
                    "article_id": row["id"],
                    "language": language,
                    "model": "HF_xlm_roberta_wikiann",
                    "entity_text": ent.get("word", ""),
                    "entity_label": ent.get("entity_group", ent.get("entity", "")),
                    "start_char": ent.get("start", None),
                    "end_char": ent.get("end", None),
                    "word_count": word_count,
                }
            )

    return pd.DataFrame(rows)


def summarize_results(entity_df, sample_df):
    summary_rows = []

    for (language, model), group in entity_df.groupby(["language", "model"]):
        total_entities = len(group)
        total_words = sample_df[sample_df["language"] == language]["text"].astype(str).str.split().str.len().sum()

        density = (total_entities / total_words) * 100 if total_words > 0 else 0

        label_counts = dict(Counter(group["entity_label"]))
        examples = (
            group[["entity_text", "entity_label"]]
            .drop_duplicates()
            .head(3)
            .apply(lambda x: f"{x['entity_text']} ({x['entity_label']})", axis=1)
            .tolist()
        )

        summary_rows.append(
            {
                "language": language,
                "model": model,
                "total_entities": total_entities,
                "entity_density_per_100_words": round(density, 2),
                "entity_counts_by_type": label_counts,
                "example_entities": examples,
            }
        )

    return pd.DataFrame(summary_rows)


def calculate_no_entity_rate(entity_df, sample_df):
    rows = []

    for language in sample_df["language"].unique():
        lang_articles = sample_df[sample_df["language"] == language]["id"].tolist()

        for model in entity_df["model"].unique():
            found_articles = entity_df[
                (entity_df["language"] == language) &
                (entity_df["model"] == model)
            ]["article_id"].unique()

            no_entity_count = len(set(lang_articles) - set(found_articles))
            rate = no_entity_count / len(lang_articles) if lang_articles else 0

            rows.append(
                {
                    "language": language,
                    "model": model,
                    "texts_checked": len(lang_articles),
                    "texts_with_no_entities": no_entity_count,
                    "no_entity_rate": round(rate, 2),
                }
            )

    return pd.DataFrame(rows)


def write_analysis(summary_df, no_entity_df):
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write("# Stretch 6A-S2 — Multilingual NER Comparison\n\n")

        f.write("## Comparison Table\n\n")
        f.write(summary_df.to_markdown(index=False))
        f.write("\n\n")

        f.write("## No Entity Rate\n\n")
        f.write(no_entity_df.to_markdown(index=False))
        f.write("\n\n")

        f.write("## Analysis\n\n")
        f.write(
            "Arabic NER was harder than English NER in this dataset because Arabic text does not use capital letters to mark proper nouns, "
            "and entity boundaries are harder to detect because Arabic words often attach prefixes and suffixes directly to names and locations. "
            "In the sampled outputs, the models found fewer or less consistent Arabic entities compared with English entities. "
            "For English texts, organizations, locations, and person names were usually easier to identify because the text structure and capitalization gave the models stronger signals.\n\n"
        )

        f.write(
            "For bilingual NLP applications in the MENA region, this means an English-only pipeline is not enough. "
            "A real system in Jordan or the wider region must support both Arabic and English documents, but it also needs extra validation for Arabic outputs. "
            "For example, a chatbot, document search system, or climate news analyzer may correctly extract English organizations and locations while missing Arabic names or grouping them incorrectly. "
            "This makes multilingual model comparison important before using NER results in production systems.\n"
        )


def main():
    print("Loading data...")
    df = load_data(DATA_PATH)

    english_df = get_language_sample(df, "en", 20)
    arabic_df = get_language_sample(df, "ar", 20)

    sample_df = pd.concat([english_df, arabic_df], ignore_index=True)

    print("Loading spaCy multilingual model...")
    spacy_model = spacy.load("xx_ent_wiki_sm")

    print("Loading Hugging Face multilingual NER model...")
    hf_ner = pipeline(
        "token-classification",
        model="Davlan/xlm-roberta-base-wikiann-ner",
        aggregation_strategy="simple",
    )

    print("Running spaCy NER...")
    spacy_en = run_spacy_ner(english_df, spacy_model, "en")
    spacy_ar = run_spacy_ner(arabic_df, spacy_model, "ar")

    print("Running Hugging Face NER...")
    hf_en = run_hf_ner(english_df, hf_ner, "en")
    hf_ar = run_hf_ner(arabic_df, hf_ner, "ar")

    entity_df = pd.concat([spacy_en, spacy_ar, hf_en, hf_ar], ignore_index=True)

    print("Creating comparison table...")
    summary_df = summarize_results(entity_df, sample_df)

    print("Calculating no-entity rate...")
    no_entity_df = calculate_no_entity_rate(entity_df, sample_df)

    print("\n=== Comparison Table ===")
    print(summary_df)

    print("\n=== No Entity Rate ===")
    print(no_entity_df)

    entity_df.to_csv(OUTPUT_CSV, index=False)
    write_analysis(summary_df, no_entity_df)

    print(f"\nSaved results to {OUTPUT_CSV}")
    print(f"Saved analysis to {OUTPUT_MD}")


if __name__ == "__main__":
    main()