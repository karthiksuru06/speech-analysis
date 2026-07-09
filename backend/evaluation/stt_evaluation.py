"""
Phase 6 - STT Evaluation Suite
Computes WER, CER, per-sample error analysis, and generates evaluation reports.
Designed for the custom CNN + BiGRU + CTC speech-to-text model.
"""

import os
import sys
import json
import time
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter

# Add parent to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.models.stt_model import SpeechToTextModel, VOCAB_SIZE, IDX_TO_CHAR
from app.training.evaluate import compute_wer, compute_cer, edit_distance
from app.services.audio_utils import compute_mel_spectrogram, load_audio, normalize_audio, trim_silence
from app.config import settings

# Try to import the STT service (which uses Whisper as primary engine)
try:
    from app.services.stt_service import STTService
    HAS_STT_SERVICE = True
except ImportError:
    HAS_STT_SERVICE = False


# ---------------------------------------------------------------------------
# Evaluation Dataset Helpers
# ---------------------------------------------------------------------------

def load_evaluation_dataset(manifest_path: str) -> List[Dict]:
    """
    Load evaluation dataset from a JSONL manifest.
    Each line: {"audio_path": "...", "text": "ground truth transcript"}
    """
    samples = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            samples.append({
                "audio_path": entry["audio_path"],
                "reference": entry["text"].strip().lower(),
            })
    return samples


def create_demo_dataset(num_samples: int = 20) -> List[Dict]:
    """
    Create a synthetic demo dataset for evaluation testing.
    Uses random mel spectrograms paired with known reference texts.
    Useful when no real audio dataset is available.
    """
    references = [
        "hello world",
        "the quick brown fox jumps over the lazy dog",
        "speech recognition is a challenging problem",
        "deep learning has transformed natural language processing",
        "convolutional neural networks extract local features",
        "recurrent networks model sequential dependencies",
        "connectionist temporal classification enables alignment free training",
        "beam search decoding improves transcription accuracy",
        "language models provide contextual scoring",
        "mel spectrograms represent audio frequency content",
        "the cat sat on the mat",
        "good morning how are you today",
        "artificial intelligence is reshaping the world",
        "this is a test of the speech to text system",
        "python is a popular programming language",
        "pytorch enables flexible deep learning research",
        "data augmentation improves model robustness",
        "transfer learning reduces training data requirements",
        "attention mechanisms focus on relevant information",
        "end to end models simplify the pipeline",
    ]
    samples = []
    for i in range(min(num_samples, len(references))):
        # Generate synthetic mel spectrogram (random noise)
        duration_sec = max(1.0, len(references[i].split()) * 0.4)
        time_steps = int(duration_sec * settings.sample_rate / settings.hop_length)
        mel = np.random.randn(settings.n_mels, time_steps).astype(np.float32)
        samples.append({
            "mel": mel,
            "reference": references[i],
            "id": f"demo_{i:03d}",
        })
    return samples


# ---------------------------------------------------------------------------
# Core Evaluation
# ---------------------------------------------------------------------------

class STTEvaluator:
    """Comprehensive STT evaluation with WER, CER, and error analysis."""

    def __init__(self, model: SpeechToTextModel, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()

    def evaluate_dataset(
        self,
        samples: List[Dict],
        use_beam_search: bool = False,
        beam_width: int = 10,
        lm=None,
        lm_weight: float = 0.3,
    ) -> Dict:
        """
        Run full evaluation on a dataset.
        Returns WER, CER, per-sample results, and error analysis.
        """
        references = []
        hypotheses = []
        per_sample = []
        total_inference_ms = 0.0

        for sample in samples:
            ref = sample["reference"]

            # Get mel spectrogram
            if "mel" in sample:
                mel = sample["mel"]
            elif "audio_path" in sample:
                audio, _ = load_audio(sample["audio_path"], sr=settings.sample_rate)
                audio = normalize_audio(trim_silence(audio))
                mel = compute_mel_spectrogram(audio)
            else:
                continue

            mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(self.device)
            input_lengths = torch.tensor([mel.shape[1]], device=self.device)

            # Inference with timing
            start_t = time.perf_counter()
            with torch.no_grad():
                logits, out_lengths = self.model(mel_tensor, input_lengths)
                if use_beam_search:
                    hyp_list = self.model.beam_search_decode(
                        logits, beam_width=beam_width, lm=lm, lm_weight=lm_weight
                    )
                else:
                    hyp_list = self.model.greedy_decode(logits)
            elapsed_ms = (time.perf_counter() - start_t) * 1000
            total_inference_ms += elapsed_ms

            hyp = hyp_list[0] if hyp_list else ""
            references.append(ref)
            hypotheses.append(hyp)

            # Per-sample metrics
            ref_words = ref.split()
            hyp_words = hyp.split()
            sample_wer = edit_distance(ref_words, hyp_words) / max(len(ref_words), 1)
            sample_cer = edit_distance(list(ref), list(hyp)) / max(len(ref), 1)

            per_sample.append({
                "id": sample.get("id", sample.get("audio_path", "")),
                "reference": ref,
                "hypothesis": hyp,
                "wer": round(sample_wer, 4),
                "cer": round(sample_cer, 4),
                "ref_words": len(ref_words),
                "hyp_words": len(hyp_words),
                "inference_ms": round(elapsed_ms, 2),
            })

        # Aggregate metrics
        overall_wer = compute_wer(references, hypotheses)
        overall_cer = compute_cer(references, hypotheses)
        error_analysis = self._error_analysis(references, hypotheses)

        return {
            "overall_wer": round(overall_wer, 4),
            "overall_cer": round(overall_cer, 4),
            "num_samples": len(samples),
            "total_inference_ms": round(total_inference_ms, 2),
            "avg_inference_ms": round(total_inference_ms / max(len(samples), 1), 2),
            "per_sample": per_sample,
            "error_analysis": error_analysis,
            "decoding": "beam_search" if use_beam_search else "greedy",
        }

    def _error_analysis(self, references: List[str], hypotheses: List[str]) -> Dict:
        """
        Detailed error analysis: substitution/insertion/deletion breakdown,
        most confused words, error distribution by utterance length.
        """
        total_sub, total_ins, total_del = 0, 0, 0
        confusion_pairs = Counter()
        errors_by_length = {}

        for ref, hyp in zip(references, hypotheses):
            ref_words = ref.split()
            hyp_words = hyp.split()

            # Classify errors via alignment
            subs, ins, dels, pairs = self._align_and_classify(ref_words, hyp_words)
            total_sub += subs
            total_ins += ins
            total_del += dels
            confusion_pairs.update(pairs)

            # Errors by utterance length bucket
            bucket = self._length_bucket(len(ref_words))
            if bucket not in errors_by_length:
                errors_by_length[bucket] = {"count": 0, "total_wer": 0.0}
            errors_by_length[bucket]["count"] += 1
            sample_wer = edit_distance(ref_words, hyp_words) / max(len(ref_words), 1)
            errors_by_length[bucket]["total_wer"] += sample_wer

        # Average WER per bucket
        for bucket in errors_by_length:
            cnt = errors_by_length[bucket]["count"]
            errors_by_length[bucket]["avg_wer"] = round(
                errors_by_length[bucket]["total_wer"] / max(cnt, 1), 4
            )

        total_errors = total_sub + total_ins + total_del
        return {
            "substitutions": total_sub,
            "insertions": total_ins,
            "deletions": total_del,
            "total_errors": total_errors,
            "substitution_rate": round(total_sub / max(total_errors, 1), 4),
            "insertion_rate": round(total_ins / max(total_errors, 1), 4),
            "deletion_rate": round(total_del / max(total_errors, 1), 4),
            "top_confusions": confusion_pairs.most_common(15),
            "errors_by_utterance_length": errors_by_length,
        }

    def _align_and_classify(
        self, ref: List[str], hyp: List[str]
    ) -> Tuple[int, int, int, List[Tuple[str, str]]]:
        """Backtrace edit distance to classify each error."""
        n, m = len(ref), len(hyp)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        ops = [[""] * (m + 1) for _ in range(n + 1)]

        for i in range(n + 1):
            dp[i][0] = i
            if i > 0:
                ops[i][0] = "D"
        for j in range(m + 1):
            dp[0][j] = j
            if j > 0:
                ops[0][j] = "I"

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if ref[i - 1] == hyp[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                    ops[i][j] = "M"
                else:
                    candidates = [
                        (dp[i - 1][j - 1] + 1, "S"),
                        (dp[i - 1][j] + 1, "D"),
                        (dp[i][j - 1] + 1, "I"),
                    ]
                    best = min(candidates, key=lambda x: x[0])
                    dp[i][j] = best[0]
                    ops[i][j] = best[1]

        subs, ins, dels = 0, 0, 0
        pairs = []
        i, j = n, m
        while i > 0 or j > 0:
            op = ops[i][j]
            if op == "M":
                i -= 1
                j -= 1
            elif op == "S":
                pairs.append((ref[i - 1], hyp[j - 1]))
                subs += 1
                i -= 1
                j -= 1
            elif op == "D":
                dels += 1
                i -= 1
            elif op == "I":
                ins += 1
                j -= 1
            else:
                break

        return subs, ins, dels, pairs

    @staticmethod
    def _length_bucket(n_words: int) -> str:
        if n_words <= 3:
            return "short (1-3)"
        elif n_words <= 8:
            return "medium (4-8)"
        elif n_words <= 15:
            return "long (9-15)"
        else:
            return "very_long (16+)"


class STTServiceEvaluator:
    """Evaluates using the full STT service (Whisper primary, custom model fallback)."""

    def __init__(self, stt_service: "STTService"):
        self.stt_service = stt_service

    def evaluate_dataset(self, samples: List[Dict]) -> Dict:
        """
        Run evaluation using the full STT service pipeline.
        Uses Whisper when available for production-quality transcription.
        """
        references = []
        hypotheses = []
        per_sample = []
        total_inference_ms = 0.0
        engine = "whisper" if self.stt_service._use_whisper else "custom"

        for sample in samples:
            ref = sample["reference"]

            # Load audio from file or generate from mel
            if "audio_path" in sample:
                audio, _ = load_audio(sample["audio_path"], sr=settings.sample_rate)
            elif "mel" in sample:
                # Skip synthetic samples - service needs real audio
                per_sample.append({
                    "id": sample.get("id", ""),
                    "reference": ref,
                    "hypothesis": "[skipped: no audio file]",
                    "wer": 1.0,
                    "cer": 1.0,
                    "ref_words": len(ref.split()),
                    "hyp_words": 0,
                    "inference_ms": 0,
                })
                references.append(ref)
                hypotheses.append("")
                continue
            else:
                continue

            # Transcribe through the full service pipeline
            start_t = time.perf_counter()
            result = self.stt_service.transcribe_audio(audio)
            elapsed_ms = (time.perf_counter() - start_t) * 1000
            total_inference_ms += elapsed_ms

            hyp = result.get("text", "").strip().lower()
            references.append(ref)
            hypotheses.append(hyp)

            ref_words = ref.split()
            hyp_words = hyp.split()
            sample_wer = edit_distance(ref_words, hyp_words) / max(len(ref_words), 1)
            sample_cer = edit_distance(list(ref), list(hyp)) / max(len(ref), 1)

            per_sample.append({
                "id": sample.get("id", sample.get("audio_path", "")),
                "reference": ref,
                "hypothesis": hyp,
                "wer": round(sample_wer, 4),
                "cer": round(sample_cer, 4),
                "ref_words": len(ref_words),
                "hyp_words": len(hyp_words),
                "inference_ms": round(elapsed_ms, 2),
            })

        overall_wer = compute_wer(references, hypotheses)
        overall_cer = compute_cer(references, hypotheses)

        return {
            "engine": engine,
            "overall_wer": round(overall_wer, 4),
            "overall_cer": round(overall_cer, 4),
            "num_samples": len(samples),
            "total_inference_ms": round(total_inference_ms, 2),
            "avg_inference_ms": round(total_inference_ms / max(len(samples), 1), 2),
            "per_sample": per_sample,
            "decoding": f"service ({engine})",
        }


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------

def print_evaluation_table(results: Dict, title: str = "STT EVALUATION REPORT"):
    """Print a formatted evaluation results table."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)

    print(f"\n  Decoding Method:    {results['decoding']}")
    if "engine" in results:
        print(f"  Engine:             {results['engine']}")
    print(f"  Samples Evaluated:  {results['num_samples']}")
    print(f"  Overall WER:        {results['overall_wer']:.2%}")
    print(f"  Overall CER:        {results['overall_cer']:.2%}")
    print(f"  Avg Inference:      {results['avg_inference_ms']:.1f} ms")
    print(f"  Total Inference:    {results['total_inference_ms']:.1f} ms")

    # Per-sample table
    print("\n" + "-" * 80)
    print(f"  {'ID':<12} {'WER':>8} {'CER':>8} {'Ref Words':>10} {'Latency':>10}")
    print("-" * 80)
    for s in results["per_sample"]:
        sid = str(s["id"])[-20:] if len(str(s["id"])) > 12 else str(s["id"])[:12]
        print(f"  {sid:<20} {s['wer']:>7.2%} {s['cer']:>7.2%} {s['ref_words']:>10} {s['inference_ms']:>8.1f}ms")

    # Error analysis (only present for custom model evaluator)
    if "error_analysis" in results:
        ea = results["error_analysis"]
        print("\n" + "-" * 80)
        print("  ERROR ANALYSIS")
        print("-" * 80)
        print(f"  Substitutions:  {ea['substitutions']:>6}  ({ea['substitution_rate']:.1%})")
        print(f"  Insertions:     {ea['insertions']:>6}  ({ea['insertion_rate']:.1%})")
        print(f"  Deletions:      {ea['deletions']:>6}  ({ea['deletion_rate']:.1%})")
        print(f"  Total Errors:   {ea['total_errors']:>6}")

        if ea["top_confusions"]:
            print("\n  Top Confusion Pairs (ref -> hyp):")
            for (ref_w, hyp_w), count in ea["top_confusions"][:10]:
                print(f"    '{ref_w}' -> '{hyp_w}'  ({count}x)")

        if ea["errors_by_utterance_length"]:
            print("\n  WER by Utterance Length:")
            for bucket, info in sorted(ea["errors_by_utterance_length"].items()):
                print(f"    {bucket:<20} avg_wer={info['avg_wer']:.2%}  (n={info['count']})")

    print("\n" + "=" * 80)


def save_results_json(results: Dict, output_path: str):
    """Save evaluation results to JSON."""
    # Convert tuples in top_confusions to lists for JSON serialization
    results_copy = json.loads(json.dumps(results, default=str))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_copy, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")


# ---------------------------------------------------------------------------
# Error Analysis Strategy Document
# ---------------------------------------------------------------------------

ERROR_ANALYSIS_STRATEGY = """
================================================================================
  STT ERROR ANALYSIS STRATEGY
================================================================================

1. QUANTITATIVE METRICS
   - Word Error Rate (WER): Primary metric. Target < 20% for demo, < 10% production.
   - Character Error Rate (CER): Granular metric. Usually lower than WER.
   - Substitution/Insertion/Deletion ratios reveal systematic model biases.

2. QUALITATIVE ERROR CATEGORIES
   a) Acoustic Confusions
      - Phonetically similar words: "cat" vs "cap", "three" vs "tree"
      - Strategy: Analyze top confusion pairs from alignment backtrace.

   b) Deletion Errors (Missing Words)
      - Short function words ("a", "the", "is") often dropped by CTC.
      - Strategy: Track deletion rate by word frequency class.

   c) Insertion Errors (Hallucinated Words)
      - Model predicts words not in reference, often repeated segments.
      - Strategy: Flag hypotheses longer than references by >20%.

   d) Out-of-Vocabulary (OOV) Issues
      - Proper nouns, technical terms, numbers not in training vocab.
      - Strategy: Maintain OOV word list; measure WER on OOV-containing samples.

   e) Length-Dependent Degradation
      - Very short utterances: insufficient context for CTC alignment.
      - Very long utterances: GRU hidden state saturation.
      - Strategy: Bucket WER by utterance length.

3. SYSTEMATIC ANALYSIS PIPELINE
   Step 1: Run evaluation, collect per-sample WER/CER.
   Step 2: Sort samples by WER descending -> inspect worst performers.
   Step 3: Classify errors in worst 20% into categories above.
   Step 4: Check attention/CTC spike patterns for alignment issues.
   Step 5: Cross-reference with audio SNR (noisy samples degrade WER).

4. IMPROVEMENT ACTIONS
   - High substitutions -> augment with noise, speed perturbation.
   - High deletions -> adjust CTC blank penalty in beam search.
   - High insertions -> increase LM weight in beam search.
   - Length issues -> add curriculum training or attention windowing.

5. CONFIDENCE CALIBRATION
   - Compare model confidence scores vs actual correctness.
   - Expected: high-confidence words should have low error rate.
   - Plot reliability diagram (confidence vs accuracy per bin).
================================================================================
"""


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def run_evaluation(
    manifest_path: Optional[str] = None,
    use_beam_search: bool = False,
    output_path: Optional[str] = None,
):
    """Run the full STT evaluation pipeline.

    Evaluates through the full STT service (Whisper primary) for production
    metrics, and optionally through the custom model for comparison.
    """
    device = torch.device(settings.device)

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    if manifest_path and os.path.exists(manifest_path):
        print(f"Loading dataset: {manifest_path}")
        samples = load_evaluation_dataset(manifest_path)
    else:
        default_manifest = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "manifest.jsonl"
        )
        if os.path.exists(default_manifest):
            print(f"Found default manifest: {default_manifest}")
            samples = load_evaluation_dataset(default_manifest)
            if len(samples) > 30:
                import random
                random.seed(42)
                samples = random.sample(samples, 30)
            print(f"Using {len(samples)} real audio samples for evaluation.")
        else:
            print("No manifest found. Using synthetic demo dataset (results will be inaccurate).")
            samples = create_demo_dataset(20)

    # ------------------------------------------------------------------
    # 2. Service-level evaluation (Whisper primary — production quality)
    # ------------------------------------------------------------------
    service_results = None
    if HAS_STT_SERVICE:
        print("\n--- Service-Level Evaluation (Whisper primary) ---")
        try:
            stt_service = STTService()
            service_evaluator = STTServiceEvaluator(stt_service)
            engine_name = "Whisper" if stt_service._use_whisper else "Custom model"
            print(f"STT engine: {engine_name}")
            print(f"Evaluating {len(samples)} samples through full service pipeline...")
            service_results = service_evaluator.evaluate_dataset(samples)
            print_evaluation_table(service_results, title="STT SERVICE EVALUATION (Production)")
        except Exception as e:
            print(f"Service evaluation failed: {e}")
            print("Falling back to custom model evaluation only.")

    # ------------------------------------------------------------------
    # 3. Custom model evaluation (for comparison / research)
    # ------------------------------------------------------------------
    print("\n--- Custom Model Evaluation ---")
    print("Loading custom STT model...")
    model = SpeechToTextModel(
        n_mels=settings.n_mels,
        hidden_size=settings.stt_hidden_size,
        num_gru_layers=settings.stt_num_layers,
        vocab_size=VOCAB_SIZE,
    ).to(device)

    checkpoint_path = os.path.join(settings.model_dir, settings.stt_checkpoint)
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("WARNING: No checkpoint found. Evaluating untrained model (demo).")

    evaluator = STTEvaluator(model, device)

    # Load LM for beam search
    lm = None
    if use_beam_search:
        from app.models.language_model import NgramLanguageModel, build_default_ngram_lm
        lm_path = os.path.join(settings.model_dir, settings.lm_checkpoint)
        if os.path.exists(lm_path):
            lm = NgramLanguageModel()
            lm.load(lm_path)
            print(f"Loaded n-gram LM from {lm_path}")
        else:
            lm = build_default_ngram_lm()
            try:
                lm.save(lm_path)
                print(f"Built and saved n-gram LM to {lm_path}")
            except Exception:
                print("Built default n-gram LM for beam search.")

    print(f"\nEvaluating {len(samples)} samples (decoding: {'beam' if use_beam_search else 'greedy'})...")
    custom_results = evaluator.evaluate_dataset(
        samples, use_beam_search=use_beam_search, lm=lm, lm_weight=settings.lm_weight,
    )
    print_evaluation_table(custom_results, title="STT CUSTOM MODEL EVALUATION (Research)")

    # ------------------------------------------------------------------
    # 4. Summary comparison
    # ------------------------------------------------------------------
    if service_results:
        print("\n" + "=" * 80)
        print("  EVALUATION SUMMARY")
        print("=" * 80)
        print(f"  {'Engine':<30} {'WER':>10} {'CER':>10} {'Avg Latency':>14}")
        print("  " + "-" * 64)
        print(f"  {'Service (' + service_results.get('engine', 'whisper') + ')':<30} "
              f"{service_results['overall_wer']:>9.2%} {service_results['overall_cer']:>9.2%} "
              f"{service_results['avg_inference_ms']:>11.1f} ms")
        print(f"  {'Custom model (' + custom_results['decoding'] + ')':<30} "
              f"{custom_results['overall_wer']:>9.2%} {custom_results['overall_cer']:>9.2%} "
              f"{custom_results['avg_inference_ms']:>11.1f} ms")
        print("=" * 80)

    # ------------------------------------------------------------------
    # 5. Save results and print strategy
    # ------------------------------------------------------------------
    combined_results = {
        "service": service_results,
        "custom_model": custom_results,
    }

    if output_path:
        save_results_json(combined_results, output_path)

    print(ERROR_ANALYSIS_STRATEGY)

    # Return the service results as primary (or custom if service unavailable)
    return service_results if service_results else custom_results


# ---------------------------------------------------------------------------
# Example Output Table (for documentation / viva reference)
# ---------------------------------------------------------------------------

EXAMPLE_OUTPUT_TABLE = """
================================================================================
  EXAMPLE STT EVALUATION OUTPUT (Expected with trained model)
================================================================================

  Decoding Method:    greedy
  Samples Evaluated:  100
  Overall WER:        18.42%
  Overall CER:        7.63%
  Avg Inference:      45.2 ms

  -----------------------------------------------------------------------
  ID            WER      CER   Ref Words    Latency
  -----------------------------------------------------------------------
  sample_001   0.00%   0.00%          3       12.3ms
  sample_002  14.29%   4.35%          7       28.7ms
  sample_003  20.00%   8.33%          5       22.1ms
  sample_004  33.33%  15.00%         12       51.4ms
  sample_005   0.00%   0.00%          4       18.9ms
  ...

  ERROR ANALYSIS
  -----------------------------------------------------------------------
  Substitutions:    47  (52.2%)
  Insertions:       18  (20.0%)
  Deletions:        25  (27.8%)
  Total Errors:     90

  Top Confusion Pairs (ref -> hyp):
    'the' -> 'a'      (6x)
    'is' -> 'his'     (4x)
    'in' -> 'an'      (3x)
    'cat' -> 'cap'    (2x)

  WER by Utterance Length:
    short (1-3)          avg_wer=25.00%  (n=15)
    medium (4-8)         avg_wer=16.20%  (n=50)
    long (9-15)          avg_wer=19.80%  (n=30)
    very_long (16+)      avg_wer=22.50%  (n=5)
================================================================================
"""


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="STT Evaluation Suite")
    parser.add_argument("--manifest", type=str, default=None, help="Path to JSONL manifest file")
    parser.add_argument("--beam", action="store_true", help="Use beam search decoding")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    run_evaluation(
        manifest_path=args.manifest,
        use_beam_search=args.beam,
        output_path=args.output or os.path.join(os.path.dirname(__file__), "stt_results.json"),
    )
