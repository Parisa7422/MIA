import pytest
import numpy as np
import pandas as pd
from analysis import analyze_idea_quality, is_meaningful_idea, compute_project_stats


# -------------------------------------------------------------------
# Tests for analyze_idea_quality
# -------------------------------------------------------------------

def test_strong_idea_returns_strong_level():
    idea = """
    I want to build a platform that helps Dutch independent journalists automatically detect
    AI-generated content in submitted videos using computer vision and machine learning.
    The tool will be developed in collaboration with NPO and the University of Amsterdam,
    addressing EU AI Act transparency requirements. It can be completed within 5 months,
    with findings shared publicly through workshops and open-source publications.
    """
    result = analyze_idea_quality(idea)
    assert result["level"] == "Strong"
    assert result["score"] >= 75


def test_weak_idea_returns_weak_level():
    idea = "I want to make an app for news."
    result = analyze_idea_quality(idea)
    assert result["level"] == "Weak"
    assert result["score"] < 50


def test_word_count_is_correct():
    idea = "This is a test idea with exactly nine words here."
    result = analyze_idea_quality(idea)
    assert result["word_count"] == 10


def test_flags_returned_for_short_idea():
    idea = "I want to build something."
    result = analyze_idea_quality(idea)
    assert len(result["flags"]) > 0


def test_no_flags_for_strong_idea():
    idea = """
    I want to develop an AI-powered fact-checking tool for Dutch independent journalists
    that automatically verifies claims by cross-referencing verified data sources and public databases.
    The tool will be built in collaboration with NOS and the University of Amsterdam,
    addressing EU AI Act transparency requirements. It will be completed within 5 months,
    with findings shared publicly through workshops and open-source publications.
    Both the media partner and the knowledge institution will invest time and resources.
    """
    result = analyze_idea_quality(idea)
    assert result["level"] == "Strong"


def test_empty_string_raises_value_error():
    with pytest.raises(ValueError):
        analyze_idea_quality("")


def test_non_string_raises_value_error():
    with pytest.raises(ValueError):
        analyze_idea_quality(123)


def test_score_is_between_0_and_100():
    idea = "Some idea about media and Dutch journalism using AI tools."
    result = analyze_idea_quality(idea)
    assert 0 <= result["score"] <= 100


# -------------------------------------------------------------------
# Tests for is_meaningful_idea
# -------------------------------------------------------------------

def test_blacklisted_idea_returns_false():
    assert is_meaningful_idea("test") is False
    assert is_meaningful_idea("my idea") is False
    assert is_meaningful_idea("just testing") is False


def test_too_short_idea_returns_false():
    assert is_meaningful_idea("hello") is False


def test_meaningful_idea_returns_true():
    idea = "I want to build a tool for Dutch media companies using AI and data."
    assert is_meaningful_idea(idea) is True


# -------------------------------------------------------------------
# Tests for compute_project_stats
# -------------------------------------------------------------------

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "title": ["Project A", "Project B", "Project C", "Project D"],
        "description": [
            "A short description of project A with some words.",
            "Project B focuses on computer vision and data science research.",
            "This is project C which involves media and journalism innovation.",
            "Project D is about AI and Dutch media collaboration tools.",
        ],
        "collaboration": [True, True, False, False],
        "status": ["In Progress", "Validated", "In Progress", "Validated"],
    })


def test_total_projects(sample_df):
    stats = compute_project_stats(sample_df)
    assert stats["total"] == 4


def test_collaboration_count(sample_df):
    stats = compute_project_stats(sample_df)
    assert stats["collab_open"] == 2
    assert stats["collab_rate"] == 50.0


def test_status_counts(sample_df):
    stats = compute_project_stats(sample_df)
    assert stats["status_counts"]["In Progress"] == 2
    assert stats["status_counts"]["Validated"] == 2


def test_description_lengths_are_valid(sample_df):
    stats = compute_project_stats(sample_df)
    assert stats["avg_desc_length"] > 0
    assert stats["max_desc_length"] >= stats["min_desc_length"]


def test_empty_dataframe_raises_value_error():
    with pytest.raises(ValueError):
        compute_project_stats(pd.DataFrame())


def test_missing_columns_raises_value_error():
    df = pd.DataFrame({"title": ["A"], "description": ["B"]})
    with pytest.raises(ValueError):
        compute_project_stats(df)
