import streamlit as st
from summarizer import AbstractiveSummarizer

st.set_page_config(page_title="AI Text Summarizer", page_icon="📝", layout="centered")


@st.cache_resource(show_spinner="Loading summarization model (first run only)...")
def load_summarizer():
    return AbstractiveSummarizer()


st.title("📝 AI Text Summarizer")
st.caption("Powered by facebook/bart-large-cnn")

summarizer = load_summarizer()

text_input = st.text_area(
    "Paste the text you want to summarize:",
    height=250,
    placeholder="Paste an article, report, or any long text here..."
)

col1, col2 = st.columns(2)
with col1:
    max_length = st.slider("Max summary length", 30, 300, 130, step=10)
with col2:
    min_length = st.slider("Min summary length", 10, 100, 30, step=5)

if st.button("Summarize", type="primary", use_container_width=True):
    if not text_input.strip():
        st.warning("Please paste some text first.")
    else:
        with st.spinner("Summarizing..."):
            summary = summarizer.summarize(
                text_input,
                max_length=max_length,
                min_length=min_length
            )
        st.subheader("Summary")
        st.write(summary)

        word_count_before = len(text_input.split())
        word_count_after = len(summary.split())
        st.caption(
            f"Original: {word_count_before} words → Summary: {word_count_after} words "
            f"({round(100 * (1 - word_count_after / max(word_count_before, 1)))}% shorter)"
        )
