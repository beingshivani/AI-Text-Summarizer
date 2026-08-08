import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rouge_score import rouge_scorer


class AbstractiveSummarizer:
    def __init__(self, model_name="facebook/bart-large-cnn", local_dir="saved_model"):
        """
        model_name: the Hugging Face Hub model id, used only if no local copy exists yet.
        local_dir: folder where the model/tokenizer are cached on disk after the first run.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.local_dir = local_dir

        # If a local copy already exists, load from disk (fast, no internet needed).
        # Otherwise download from the Hub once, then save a local copy for next time.
        if os.path.isdir(self.local_dir) and os.listdir(self.local_dir):
            load_from = self.local_dir
        else:
            load_from = self.model_name

        self.tokenizer = AutoTokenizer.from_pretrained(load_from)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(load_from).to(self.device)
        self.model.eval()

        if load_from == self.model_name:
            self.save_local()

    def save_local(self):
        """Persist the model + tokenizer to disk so future runs skip the download."""
        os.makedirs(self.local_dir, exist_ok=True)
        self.tokenizer.save_pretrained(self.local_dir)
        self.model.save_pretrained(self.local_dir)

    def _chunk_text(self, text, chunk_word_size=600, overlap=50):
        """
        Long documents exceed the model's max token limit (~1024 tokens for BART).
        Split into word-based chunks so each chunk summarizes cleanly on its own.
        """
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_word_size):
            chunk = " ".join(words[i:i + chunk_word_size])
            chunks.append(chunk)
        return chunks

    def _generate(self, text, max_length=130, min_length=30, num_beams=4):
        inputs = self.tokenizer(
            text,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            summary_ids = self.model.generate(
                **inputs,
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,       # beam search improves fluency over greedy decoding
                length_penalty=2.0,        # >1 discourages overly short outputs
                no_repeat_ngram_size=3,    # avoids repeated phrases, common BART artifact
                early_stopping=True
            )

        return self.tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

    def summarize(self, text, max_length=130, min_length=30):
        text = text.strip()
        if not text:
            return ""

        chunks = self._chunk_text(text)
        chunk_summaries = [self._generate(chunk, max_length, min_length) for chunk in chunks]
        combined = " ".join(chunk_summaries)

        # If multiple chunks were summarized separately, do one final pass
        # to merge them into a single coherent summary
        if len(chunk_summaries) > 1:
            return self._generate(combined, max_length, min_length)

        return combined
        
    def evaluate_rouge(self, generated_summary, reference_summary):
        """
        Compares a generated summary against a human-written reference summary
        using ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
 
        ROUGE-1: unigram (single word) overlap - measures basic content coverage.
        ROUGE-2: bigram (two-word sequence) overlap - measures phrasing/fluency alignment.
        ROUGE-L: longest common subsequence - measures sentence-level structural similarity.
 
        Args:
            generated_summary: the summary produced by this model (e.g. from summarize()).
            reference_summary: the human-written "ground truth" summary to compare against.
 
        Returns:
            dict with rouge1, rouge2, and rougeL F1 scores, each rounded to 4 decimals.
        """
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        # Note the argument order: reference first, generated second.
        scores = scorer.score(reference_summary, generated_summary)
 
        return {
            "rouge1": round(scores["rouge1"].fmeasure, 4),
            "rouge2": round(scores["rouge2"].fmeasure, 4),
            "rougeL": round(scores["rougeL"].fmeasure, 4),
        }
   
