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

        # ---------- Effective reduction stats ----------
        word_count_before = len(text_input.split())
        word_count_after = len(summary.split())
        word_reduction_pct = 100 * (1 - word_count_after / max(word_count_before, 1))

        token_count_before = len(summarizer.tokenizer.encode(text_input))
        token_count_after = len(summarizer.tokenizer.encode(summary))
        token_reduction_pct = 100 * (1 - token_count_after / max(token_count_before, 1))

        compression_ratio = word_count_before / max(word_count_after, 1)

        st.subheader("Reduction Stats")
        m1, m2, m3 = st.columns(3)
        m1.metric("Word reduction", f"{word_reduction_pct:.1f}%",
                   f"{word_count_before} → {word_count_after} words")
        m2.metric("Token reduction", f"{token_reduction_pct:.1f}%",
                   f"{token_count_before} → {token_count_after} tokens")
        m3.metric("Compression ratio", f"{compression_ratio:.2f}:1")
