import re
import numpy as np
import pandas as pd


def analyze_idea_quality(text: str) -> dict:
    """
    Analyze the quality of a submitted idea using heuristic scoring.

    Checks word count, sentence structure, presence of relevant keywords,
    and specificity indicators. Returns a quality report with a score and flags.

    :param text: The raw idea text submitted by the user.
    :return: A dict with 'score' (0-100), 'level', 'flags', and 'word_count'.
    :raises ValueError: If the input text is empty or not a string.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string.")
    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    words = text.strip().split()
    sentences = re.split(r'[.!?]+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 3]

    word_count = len(words)
    sentence_count = len(sentences)
    avg_sentence_length = np.mean([len(s.split()) for s in sentences]) if sentences else 0

    relevance_keywords = [
        "media", "dutch", "platform", "ai", "data", "innovation",
        "collaboration", "research", "journalism", "digital", "users",
        "tool", "system", "knowledge", "institution", "company"
    ]
    specificity_keywords = [
        "because", "in order to", "which", "by", "using", "through",
        "will", "would", "develop", "build", "create", "implement"
    ]

    text_lower = text.lower()
    relevance_hits = sum(1 for kw in relevance_keywords if kw in text_lower)
    specificity_hits = sum(1 for kw in specificity_keywords if kw in text_lower)

    length_score = min(word_count / 1.5, 40)
    relevance_score = min(relevance_hits * 5, 30)
    specificity_score = min(specificity_hits * 5, 20)
    structure_score = min(sentence_count * 2, 10)

    total = int(length_score + relevance_score + specificity_score + structure_score)
    total = min(total, 100)

    if total >= 75:
        level = "Strong"
    elif total >= 50:
        level = "Moderate"
    else:
        level = "Weak"

    flags = []
    if word_count < 30:
        flags.append("Your idea is quite short — try to add more detail.")
    if relevance_hits < 3:
        flags.append("Try mentioning the industry, target users, or context more clearly.")
    if specificity_hits < 2:
        flags.append("Be more specific about what you will build or how.")
    if avg_sentence_length < 5:
        flags.append("Your sentences are very short — try to elaborate more.")

    return {
        "score": total,
        "level": level,
        "flags": flags,
        "word_count": word_count,
        "relevance_hits": relevance_hits,
    }


def is_meaningful_idea(text: str) -> bool:
    """
    Return True if the idea passes the minimum quality threshold.

    :param text: Raw idea text.
    :return: Boolean indicating whether the idea is ready to evaluate.
    """
    blacklist = {"this is my idea", "my idea", "test", "just testing"}
    if text.lower().strip() in blacklist:
        return False
    try:
        quality = analyze_idea_quality(text)
        return quality["score"] >= 20 and quality["word_count"] > 5
    except ValueError:
        return False


def compute_project_stats(df: pd.DataFrame) -> dict:
    """
    Compute summary statistics from the XR Lab projects dataset using numpy.

    :param df: The projects dataframe.
    :return: A dict with collaboration rate, status distribution, and description length stats.
    :raises ValueError: If the dataframe is empty or missing required columns.
    """
    required_columns = {"collaboration", "status", "description"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"Dataframe must contain columns: {required_columns}")
    if df.empty:
        raise ValueError("Dataframe is empty.")

    total = len(df)
    collab_open = int(df["collaboration"].sum())
    collab_rate = round((collab_open / total) * 100, 1)

    status_counts = df["status"].value_counts().to_dict()

    desc_lengths = np.array([len(str(d).split()) for d in df["description"]])
    avg_desc_length = round(float(np.mean(desc_lengths)), 1)
    max_desc_length = int(np.max(desc_lengths))
    min_desc_length = int(np.min(desc_lengths))

    return {
        "total": total,
        "collab_open": collab_open,
        "collab_rate": collab_rate,
        "status_counts": status_counts,
        "avg_desc_length": avg_desc_length,
        "max_desc_length": max_desc_length,
        "min_desc_length": min_desc_length,
    }
