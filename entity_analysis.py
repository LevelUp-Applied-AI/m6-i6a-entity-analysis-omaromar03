import unicodedata
from itertools import combinations
from collections import Counter

import pandas as pd
import spacy
import matplotlib.pyplot as plt
import seaborn as sns


def load_corpus(filepath):
    """Load the climate articles dataset."""
    df = pd.read_csv(filepath)
    return df


def preprocess_corpus(df):
    """Add processed_text column with NFC normalization."""
    df_copy = df.copy()

    def normalize_text(text):
        if pd.isna(text):
            return ""
        return unicodedata.normalize("NFC", str(text))

    df_copy["processed_text"] = df_copy["text"].apply(normalize_text)

    # For Arabic rows, keep normalized text unchanged.
    # We will skip Arabic during NER later.
    return df_copy


def run_ner_pipeline(df, nlp):
    """Run spaCy NER only on English articles."""
    rows = []

    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        doc = nlp(row["text"])

        for ent in doc.ents:
            rows.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
            })

    return pd.DataFrame(rows)


def aggregate_entity_stats(entity_df, articles_df):
    """Aggregate top entities, label counts, co-occurrence, and category stats."""

    # Top 20 most frequent entities
    top_entities = (
        entity_df
        .groupby(["entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
    )

    # Count entities by label
    label_counts = entity_df["entity_label"].value_counts().to_dict()

    # Co-occurrence: entities appearing in the same article
    pair_counter = Counter()

    for text_id, group in entity_df.groupby("text_id"):
        unique_entities = sorted(set(group["entity_text"]))

        for entity_a, entity_b in combinations(unique_entities, 2):
            pair_counter[(entity_a, entity_b)] += 1

    co_occurrence = pd.DataFrame(
        [
            {
                "entity_a": pair[0],
                "entity_b": pair[1],
                "co_count": count,
            }
            for pair, count in pair_counter.items()
        ]
    )

    if not co_occurrence.empty:
        co_occurrence = (
            co_occurrence
            .sort_values("co_count", ascending=False)
            .head(50)
        )

    # Per-category stats
    merged = entity_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    per_category = (
        merged
        .groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["category", "count"], ascending=[True, False])
    )

    stats = {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category,
    }

    print("Entity Statistics Summary")
    print("-------------------------")
    print("Total entities:", len(entity_df))
    print("Label counts:", label_counts)
    print("\nTop entities:")
    print(top_entities.head(10))
    print("\nTop co-occurring pairs:")
    print(co_occurrence.head(10))

    return stats


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart for the top 20 entities."""
    top_entities = stats["top_entities"]

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=top_entities,
        y="entity_text",
        x="count",
        hue="entity_label"
    )

    plt.title("Top 20 Most Frequent Entities")
    plt.xlabel("Frequency")
    plt.ylabel("Entity")
    plt.legend(title="Entity Type")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_report(stats, co_occurrence):
    """Generate a formatted entity analysis report."""
    label_counts = stats["label_counts"]
    top_entities = stats["top_entities"].head(5)

    if co_occurrence.empty:
        top_pairs = pd.DataFrame(columns=["entity_a", "entity_b", "co_count"])
    else:
        top_pairs = co_occurrence.head(3)

    report = "Entity Analysis Report\n"
    report += "======================\n\n"

    report += "Entity Counts by Type:\n"
    for label, count in label_counts.items():
        report += f"- {label}: {count}\n"

    report += "\nTop 5 Most Frequent Entities:\n"
    for _, row in top_entities.iterrows():
        report += f"- {row['entity_text']} ({row['entity_label']}): {row['count']}\n"

    report += "\nTop 3 Co-occurring Entity Pairs:\n"
    for _, row in top_pairs.iterrows():
        report += f"- {row['entity_a']} + {row['entity_b']}: {row['co_count']}\n"

    report += "\nSummary:\n"
    report += (
        "The entity analysis shows which people, organizations, locations, dates, "
        "and other named entities appear most often in the climate article corpus. "
        "The most frequent entity labels help identify the dominant focus of the dataset, "
        "while co-occurrence patterns show which entities are commonly discussed together. "
        "The category-level breakdown can be used to compare how policy, science, impact, "
        "and adaptation articles emphasize different types of entities.\n"
    )

    return report


if __name__ == "__main__":
    filepath = "data/climate_articles.csv"

    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus(filepath)

    corpus = preprocess_corpus(raw)

    print(f"Corpus: {len(corpus)} articles")
    print(f"Languages: {corpus['language'].value_counts().to_dict()}")
    print(f"Categories: {corpus['category'].value_counts().to_dict()}")

    # Run NER on English rows
    entities = run_ner_pipeline(corpus, nlp)
    print(f"\nExtracted {len(entities)} entities")

    # Aggregate statistics
    stats = aggregate_entity_stats(entities, corpus)

    print(f"\nLabel counts: {stats['label_counts']}")
    print("\nTop 5 entities:")
    print(stats["top_entities"].head())

    print("\nPer-category counts:")
    print(stats["per_category"].head())

    # Visualize
    visualize_entity_distribution(stats, "entity_distribution.png")
    print("\nVisualization saved to entity_distribution.png")

    # Generate report
    report = generate_report(stats, stats["co_occurrence"])

    with open("entity_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n{'=' * 50}")
    print(report)