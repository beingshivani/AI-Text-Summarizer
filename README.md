# 📝 AI Text Summarizer

A simple Streamlit web app that generates abstractive summaries of long text using Hugging Face's `facebook/bart-large-cnn` model.

## Features

- Paste any long text (article, report, document) and get a concise summary
- Adjustable summary length (min/max) via sliders
- Automatically chunks long text that exceeds the model's token limit
- Caches the model locally after the first run for faster subsequent loads
- Shows word count reduction stats after summarizing

## Requirements

- Python 3.9+ (Python 3.10–3.12 recommended for best compatibility with `torch`)
- At least 4GB of free disk space (for model weights)
- Internet connection (only required on first run, to download the model)

### Dependencies

Listed in `requirements.txt`:

```
streamlit
torch>=2.9
transformers<5
sentencepiece
accelerate
```

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/beingshivani/AI-Text-Summarizer.git
   cd AI-Text-Summarizer
   ```

2. **(Recommended) Create a virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the app with:

```bash
streamlit run app.py
```

This will open the app in your default browser (usually at `http://localhost:8501`).

On the **first run**, the app will download the `facebook/bart-large-cnn` model (~1.6GB) from Hugging Face and save a local copy in a `saved_model/` folder. Subsequent runs will load from this local copy and won't need an internet connection.

### How to use the app

1. Paste your text into the text area
2. Adjust the **Max summary length** and **Min summary length** sliders as needed
3. Click **Summarize**
4. View the generated summary along with a word-count comparison

## Project Structure

```
AI-Text-Summarizer/
├── app.py              # Streamlit UI
├── summarizer.py        # Model loading + summarization logic
├── requirements.txt      # Python dependencies
├── .gitignore            # Excludes venv/, saved_model/, cache files
└── README.md
```

## Notes

- `saved_model/` is excluded from version control (see `.gitignore`) since it's large and can be re-downloaded automatically by the app.
- If you're on a slow or restricted network, the first model download may time out. You can pre-download the model manually:
  ```bash
  huggingface-cli download facebook/bart-large-cnn --local-dir saved_model
  ```
- GPU acceleration is used automatically if a CUDA-compatible GPU is available; otherwise the app falls back to CPU.

## License

This project is open source. Feel free to use and modify it.
