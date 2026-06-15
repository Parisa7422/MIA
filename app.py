import os
import re
import streamlit as st
from dotenv import load_dotenv

from analysis import analyze_idea_quality, is_meaningful_idea, compute_project_stats
from data import load_projects
from llm import MIAEvaluator

# --- Load environment variables ---
load_dotenv()

# --- Page Config ---
st.set_page_config(page_title="MIA Chatbot", page_icon="🤖")


# -------------------------------------------------------------------
# Setup — cached so resources only load once per session
# -------------------------------------------------------------------

@st.cache_resource
def setup_evaluator() -> MIAEvaluator:
    """
    Initialize and return the MIAEvaluator instance.

    :return: MIAEvaluator with LLM and retriever ready.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY not found. Please add it to your .env file.")
        st.stop()
    try:
        return MIAEvaluator(api_key=api_key)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()


@st.cache_data
def get_projects():
    """
    Load and return the projects dataframe.

    :return: Cleaned projects dataframe.
    """
    try:
        return load_projects()
    except (FileNotFoundError, ValueError) as e:
        st.error(str(e))
        st.stop()


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def clean_text_block(text: str) -> str:
    """Format a text block with line breaks between numbered points."""
    parts = re.split(r"\s*(?=\d+\.\s)", text.strip())
    return "<br><br>".join(part.strip() for part in parts if part.strip())


# -------------------------------------------------------------------
# UI — Styles
# -------------------------------------------------------------------

def apply_styles() -> None:
    st.markdown("""
    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    .stTextInput, .stTextArea, .stSlider, .stMarkdown, .stCaption { color: #000000 !important; }
    .stCaption, .stMarkdown p { color: #000000 !important; opacity: 1.0 !important; }
    label, .css-16huue1, .css-1kyxreq { color: #000000 !important; }
    [data-testid="stAlertContentInfo"] { color: #061676 !important; font-weight: 500; }
    [data-testid="stAlertContentSuccess"] { color: #31a249 !important; font-weight: 500; }
    [data-testid="stAlertContentError"] { color: #aa0000 !important; font-weight: 500; }
    [data-testid="stAlertContentWarning"] { color: #eeb422 !important; font-weight: 500; }
    .stRadio > label, .stRadio div { color: #000000 !important; font-weight: 500; }
    .stButton button {
        background-color: #004466 !important;
        color: white !important;
        border-radius: 8px;
        font-weight: 500;
    }
    [data-testid="stSidebar"] { background-color: #850038; color: white !important; font-weight: 500; }
    [data-testid="stSidebar"] * { color: white !important; }
    [data-testid="stMetricValue"] { color: #000000 !important; opacity: 1 !important; }
    [data-testid="stMetricLabel"] { color: #333333 !important; opacity: 1 !important; }
    </style>
    """, unsafe_allow_html=True)


# -------------------------------------------------------------------
# UI — Pages
# -------------------------------------------------------------------

def page_chatbot(evaluator: MIAEvaluator) -> None:
    st.title("🤖 Welcome to MIA Chatbot")
    st.write("Hi! I'm MIA. I'm here to guide you through submitting your idea and help you understand how your data will be used safely.")
    st.info("By default, your idea is marked as **Private**, so only you can see it for now.")
    st.caption("💡 To be valid, your idea should involve at least one Dutch media company or knowledge institution.")

    overview_choice = st.radio(
        "Before we begin, would you like a quick overview of how your idea will be stored and protected?",
        ["Yes", "No"],
        index=None,
        horizontal=True
    )

    if overview_choice == "Yes":
        st.markdown("### 🔍 Privacy Options")
        st.markdown("""
        - 🔓 **Public** – Everyone in MIA can view and comment.
        - 🔒 **Private** – Only you can see it.
        - 👥 **Restricted** – Only selected collaborators can access it.
        """)
        privacy = st.radio("🔐 Choose your privacy setting:", ["Public", "Private", "Restricted"], index=1)
        st.success(f"✅ Privacy set to {privacy}")

        if st.radio("📘 Do you want a more detailed explanation?", ["Yes", "No"], index=None) == "Yes":
            st.markdown("""
            - 🔓 **Public**: Visible to the entire MIA community.
            - 🔒 **Private**: Only you can view the idea. Best for drafts.
            - 👥 **Restricted**: Only selected collaborators can access it.
            """)

    st.markdown("---")
    st.markdown("### 💬 Ask MIA a Question")
    st.caption("Ask anything about privacy, submission process, or how your idea will be evaluated.")

    user_question = st.text_input("What's your question?")
    if user_question:
        with st.spinner("Thinking..."):
            try:
                answer = evaluator.ask(user_question)
                st.success(f"🧠 {answer}")
            except RuntimeError as e:
                st.error(f"Something went wrong: {e}")

    st.caption("💡 You can ask follow-up questions by typing in the box again.")


def page_idea_submission(evaluator: MIAEvaluator) -> None:
    st.markdown("### ✍️ Ready to Submit?")
    st.markdown("""
Write your idea below. It will be **evaluated based on MIA's validation criteria** and you'll get instant structured feedback.
Feel free to edit your idea and evaluate again before submitting.
""")
    st.info("💡 Click 'Evaluate Idea' first. Once you're happy with the result, click 'Submit My Idea'.")
    st.header("💡 Submit Your Idea")

    if "user_idea" not in st.session_state:
        st.session_state.user_idea = ""

    user_input = st.text_area("What's your idea?", value=st.session_state.user_idea)
    if user_input != st.session_state.user_idea:
        st.session_state.user_idea = user_input

    # --- Idea quality indicator ---
    if user_input.strip():
        try:
            quality = analyze_idea_quality(user_input)
            color = "green" if quality["level"] == "Strong" else "orange" if quality["level"] == "Moderate" else "red"
            st.markdown(
                f"**Idea quality:** <span style='color:{color}; font-weight:bold'>{quality['level']}</span> "
                f"— {quality['word_count']} words",
                unsafe_allow_html=True
            )
            for flag in quality["flags"]:
                st.caption(f"💡 {flag}")
        except ValueError:
            pass

    evaluate_col, submit_col = st.columns([1, 1])

    with evaluate_col:
        evaluate_clicked = st.button("🔍 Evaluate Idea")

    with submit_col:
        submit_disabled = not st.session_state.get("idea_evaluated", False) or st.session_state.get("submitted", False)
        submit_clicked = st.button("📤 Submit My Idea", disabled=submit_disabled)

    # --- Evaluate ---
    if evaluate_clicked:
        idea_text = st.session_state.user_idea.strip()
        if not is_meaningful_idea(idea_text):
            st.warning("⚠️ Please enter a more detailed and meaningful idea before evaluation.")
            st.stop()

        with st.spinner("Evaluating with MIA's criteria..."):
            try:
                response = evaluator.evaluate(idea_text)
                st.session_state.structured_response = response
                st.session_state.idea_evaluated = True
                st.session_state.submitted = False
                st.rerun()
            except RuntimeError as e:
                st.warning(f"⚠️ Evaluation failed: {e}")

    # --- Submit ---
    if submit_clicked and st.session_state.get("idea_evaluated"):
        st.session_state.submitted = True
        st.session_state.submitted_idea = st.session_state.user_idea
        parsed = MIAEvaluator.parse_evaluation(st.session_state.structured_response)
        st.session_state.submitted_score = parsed["score"] if parsed["score"] else "N/A"

    # --- After Submission ---
    if st.session_state.get("submitted", False):
        st.subheader("✅ Your Idea Has Been Submitted")
        st.markdown(f"**Your idea:** {st.session_state.submitted_idea}")
        st.markdown(f"**Score based on criteria:** {st.session_state.submitted_score}")
        st.info("📬 You will be informed by Media Campus after reviewing your idea.")

        st.markdown("### 👤 Was this evaluation helpful?")
        st.slider("Rate the evaluation (1 = poor, 5 = excellent):", 1, 5, 3, key="rating")
        st.text_input("Leave feedback (optional):", key="feedback_input")

        if st.button("Submit Feedback"):
            st.session_state.feedback_submitted = True
        if st.session_state.get("feedback_submitted"):
            st.success("✅ Your feedback was submitted. Thanks!")

    # --- Show Evaluation Results ---
    elif st.session_state.get("structured_response"):
        st.subheader("📊 Structured Evaluation")
        st.expander("🔍 Show raw evaluation text").write(st.session_state.structured_response)

        parsed = MIAEvaluator.parse_evaluation(st.session_state.structured_response)

        st.markdown("### ✅ Top 3 Strengths")
        st.markdown(
            f"<div style='color:green'>{clean_text_block(parsed['strengths'])}</div>" if parsed["strengths"] else "_No strengths found._",
            unsafe_allow_html=True
        )

        st.markdown("### ⚠️ Top 3 Weaknesses")
        st.markdown(
            f"<div style='color:orange'>{clean_text_block(parsed['weaknesses'])}</div>" if parsed["weaknesses"] else "_No weaknesses listed._",
            unsafe_allow_html=True
        )

        if parsed["score"]:
            s = parsed["score"]
            color = "green" if s >= 7 else "orange" if s >= 4 else "red"
            st.progress(int(s * 10))
            st.markdown(
                f"### 🎯 Final Score: <span style='font-size:22px; color:{color}; font-weight:bold'>{s}/10</span>",
                unsafe_allow_html=True
            )
        else:
            st.markdown("### 🎯 Final Score: _Not provided_")

        if parsed["justification"]:
            st.markdown("### Justification")
            st.markdown(parsed["justification"])


def page_explore_ideas(df) -> None:
    if "selected_idea" not in st.session_state:
        st.session_state.selected_idea = None

    st.markdown("### 🔍 Explore Ideas")

    try:
        stats = compute_project_stats(df)
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Projects", stats["total"])
        col2.metric("Open for Collaboration", f"{stats['collab_open']} ({stats['collab_rate']}%)")
        col3.metric("Avg Description Length", f"{stats['avg_desc_length']} words")
    except ValueError as e:
        st.warning(f"Could not compute project stats: {e}")

    st.markdown("---")
    search_query = st.text_input("Search ideas:")

    import pandas as pd
    filtered_ideas = df[
        df["title"].str.lower().str.contains(search_query.lower()) |
        df["description"].str.lower().str.contains(search_query.lower())
    ]

    for row_start in range(0, len(filtered_ideas), 2):
        cols = st.columns(2)
        row_data = filtered_ideas.iloc[row_start:row_start + 2]

        for idx, (_, idea) in enumerate(row_data.iterrows()):
            with cols[idx]:
                img_url = (
                    idea["img_url"]
                    if "img_url" in idea and pd.notna(idea["img_url"])
                    else "https://custom-images.strikinglycdn.com/res/hrscywv4p/image/upload/c_limit,fl_lossy,h_300,w_300,f_auto,q_auto/2718204/13152_615841.png"
                )
                st.image(img_url, width=200)
                st.markdown(f"### {idea['title']}")

                if idea["collaboration"]:
                    st.markdown("<span style='color:green; font-weight:bold'>🔓 Collaboration Open</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<span style='color:gray'>🔒 Collaboration Closed</span>", unsafe_allow_html=True)

                desc_words = idea["description"].split()
                short_desc = " ".join(desc_words[:10]) + "..." if len(desc_words) > 10 else idea["description"]
                st.caption(short_desc)

                if st.button("🔎 View Details", key=f"view_{row_start + idx}"):
                    st.session_state.selected_idea = idea.to_dict()
                    st.rerun()

    st.markdown('<a name="details"></a>', unsafe_allow_html=True)
    if st.session_state.selected_idea:
        idea = st.session_state.selected_idea
        st.markdown("### 📄 Idea Details")
        st.markdown(f"**Title:** {idea['title']}")
        st.markdown(f"**Status:** `{idea['status']}`")
        st.markdown(f"**Collaboration:** {'Open' if idea['collaboration'] else 'Closed'}")
        st.markdown(f"**Description:** {idea['description']}")

        if idea.get("collaboration", False):
            if st.button("🤝 Request to Join This Project"):
                st.info("✅ Your request has been sent to the owner.")
        else:
            st.button("🔒 Collaboration Closed", disabled=True)

        if st.button("⬅️ Back to Explore"):
            st.session_state.selected_idea = None
            st.rerun()


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main() -> None:
    apply_styles()

    evaluator = setup_evaluator()
    df = get_projects()

    st.sidebar.image("logo.png", width=150)
    page = st.sidebar.radio("Media Campus", ["MIA Chatbot", "Idea Submission", "Explore Ideas"])

    if page == "MIA Chatbot":
        page_chatbot(evaluator)
    elif page == "Idea Submission":
        page_idea_submission(evaluator)
    elif page == "Explore Ideas":
        page_explore_ideas(df)


if __name__ == "__main__":
    main()
