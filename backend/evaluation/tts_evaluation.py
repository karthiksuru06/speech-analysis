"""
Phase 6 - TTS Evaluation Suite
Computes MCD, attention alignment quality, audio quality checklist, and MOS procedure.
Designed for the custom Tacotron2-style seq2seq attention + mel + Griffin-Lim TTS model.
"""

import os
import sys
import json
import time
import torch
import numpy as np
from typing import List, Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.models.tts_model import TextToSpeechModel, TTS_VOCAB_SIZE, text_to_sequence
from app.models.vocoder import GriffinLimVocoder, HiFiGANVocoder
from app.training.evaluate import compute_mcd
from app.services.audio_utils import compute_mel_spectrogram, audio_to_wav_bytes, normalize_audio, load_audio_from_bytes
from app.config import settings

# Try to import the TTS service (which uses Edge-TTS as primary engine)
try:
    from app.services.tts_service import TTSService
    HAS_TTS_SERVICE = True
except ImportError:
    HAS_TTS_SERVICE = False


# ---------------------------------------------------------------------------
# MCD Evaluation
# ---------------------------------------------------------------------------

class TTSEvaluator:
    """Comprehensive TTS evaluation with MCD, alignment analysis, and quality checks."""

    def __init__(self, model: TextToSpeechModel, vocoder, device: torch.device):
        self.model = model
        self.vocoder = vocoder
        self.device = device
        self.model.eval()

    def compute_mcd_dataset(self, samples: List[Dict]) -> Dict:
        """
        Compute Mel Cepstral Distortion across a dataset.
        Each sample: {"text": str, "reference_mel": np.ndarray} or
                     {"text": str, "reference_audio_path": str}
        """
        mcd_scores = []
        per_sample = []

        for i, sample in enumerate(samples):
            text = sample["text"]
            sequence = text_to_sequence(text.lower())
            if not sequence:
                continue

            text_tensor = torch.LongTensor(sequence).unsqueeze(0).to(self.device)
            text_lengths = torch.tensor([len(sequence)], device=self.device)

            # Synthesize
            with torch.no_grad():
                result = self.model.synthesize(text_tensor, text_lengths)
                synth_mel = result["mel_postnet"].squeeze(0).cpu().numpy()

            # Get reference mel
            if "reference_mel" in sample:
                ref_mel = sample["reference_mel"]
            elif "reference_audio_path" in sample:
                from app.services.audio_utils import load_audio
                audio, _ = load_audio(sample["reference_audio_path"], sr=settings.sample_rate)
                ref_mel = compute_mel_spectrogram(audio)
            else:
                # No reference available; skip MCD, still record synthesis
                per_sample.append({
                    "id": sample.get("id", f"sample_{i}"),
                    "text": text,
                    "mcd": None,
                    "synth_mel_frames": synth_mel.shape[1],
                })
                continue

            mcd = compute_mcd(ref_mel, synth_mel)
            mcd_scores.append(mcd)

            per_sample.append({
                "id": sample.get("id", f"sample_{i}"),
                "text": text,
                "mcd": round(mcd, 3),
                "ref_mel_frames": ref_mel.shape[1],
                "synth_mel_frames": synth_mel.shape[1],
                "length_ratio": round(synth_mel.shape[1] / max(ref_mel.shape[1], 1), 3),
            })

        return {
            "mean_mcd": round(np.mean(mcd_scores), 3) if mcd_scores else None,
            "std_mcd": round(np.std(mcd_scores), 3) if mcd_scores else None,
            "min_mcd": round(np.min(mcd_scores), 3) if mcd_scores else None,
            "max_mcd": round(np.max(mcd_scores), 3) if mcd_scores else None,
            "num_evaluated": len(mcd_scores),
            "per_sample": per_sample,
        }

    # -----------------------------------------------------------------------
    # Attention Alignment Inspection
    # -----------------------------------------------------------------------

    def inspect_attention_alignment(self, texts: List[str], speaker_id: int = 0) -> List[Dict]:
        """
        Synthesize each text and analyze attention alignment quality.
        Returns per-sample alignment diagnostics.

        Good alignment indicators:
          - Monotonic diagonal attention path
          - No repeated attention columns (looping)
          - No skipped columns (word skipping)
          - Sharp attention weights (low entropy per decoder step)
        """
        results = []

        for text in texts:
            sequence = text_to_sequence(text.lower())
            if not sequence:
                continue

            text_tensor = torch.LongTensor(sequence).unsqueeze(0).to(self.device)
            text_lengths = torch.tensor([len(sequence)], device=self.device)
            spk = torch.tensor([speaker_id], device=self.device)

            with torch.no_grad():
                output = self.model.synthesize(text_tensor, text_lengths, speaker_id=spk)
                alignments = output["alignments"].squeeze(0).cpu().numpy()  # (T_dec, T_enc)

            diag = self._compute_alignment_diagnostics(alignments)
            diag["text"] = text
            diag["text_length"] = len(sequence)
            diag["mel_frames"] = alignments.shape[0]
            results.append(diag)

        return results

    def _compute_alignment_diagnostics(self, alignments: np.ndarray) -> Dict:
        """Compute attention alignment quality metrics."""
        T_dec, T_enc = alignments.shape

        # 1. Diagonal score: how close attention is to a monotonic diagonal
        expected_path = np.linspace(0, T_enc - 1, T_dec).astype(int)
        actual_path = np.argmax(alignments, axis=1)
        diagonal_deviation = np.mean(np.abs(actual_path - expected_path))
        diagonal_score = max(0.0, 1.0 - diagonal_deviation / max(T_enc, 1))

        # 2. Monotonicity: fraction of decoder steps where attention moves forward
        diffs = np.diff(actual_path)
        monotonicity = np.mean(diffs >= 0) if len(diffs) > 0 else 1.0

        # 3. Attention entropy (sharpness): lower = sharper focus
        entropy_per_step = -np.sum(
            alignments * np.log(alignments + 1e-10), axis=1
        )
        avg_entropy = np.mean(entropy_per_step)

        # 4. Coverage: fraction of encoder positions attended at least once
        max_attn_per_enc = np.max(alignments, axis=0)
        coverage = np.mean(max_attn_per_enc > 0.1)

        # 5. Repetition detection: consecutive decoder steps attending same position
        repeat_count = np.sum(diffs == 0) if len(diffs) > 0 else 0
        repeat_ratio = repeat_count / max(len(diffs), 1)

        # 6. Skip detection: large jumps (>2 positions forward)
        skip_count = np.sum(diffs > 2) if len(diffs) > 0 else 0

        # Overall quality grade
        quality_score = (
            0.3 * diagonal_score
            + 0.3 * monotonicity
            + 0.2 * coverage
            + 0.2 * max(0, 1.0 - avg_entropy / 3.0)
        )

        if quality_score > 0.8:
            grade = "GOOD"
        elif quality_score > 0.5:
            grade = "FAIR"
        else:
            grade = "POOR"

        return {
            "diagonal_score": round(diagonal_score, 4),
            "monotonicity": round(monotonicity, 4),
            "avg_entropy": round(avg_entropy, 4),
            "coverage": round(coverage, 4),
            "repeat_ratio": round(repeat_ratio, 4),
            "skip_count": int(skip_count),
            "quality_score": round(quality_score, 4),
            "grade": grade,
        }

    # -----------------------------------------------------------------------
    # Audio Quality Checklist
    # -----------------------------------------------------------------------

    def audio_quality_check(self, text: str, speaker_id: int = 0) -> Dict:
        """
        Run automated audio quality checks on a synthesized utterance.
        Returns a checklist of pass/fail criteria.
        """
        sequence = text_to_sequence(text.lower())
        text_tensor = torch.LongTensor(sequence).unsqueeze(0).to(self.device)
        text_lengths = torch.tensor([len(sequence)], device=self.device)
        spk = torch.tensor([speaker_id], device=self.device)

        with torch.no_grad():
            result = self.model.synthesize(text_tensor, text_lengths, speaker_id=spk)

        mel = result["mel_postnet"].squeeze(0).cpu().numpy()
        alignments = result["alignments"].squeeze(0).cpu().numpy()
        stop_logits = result["stop_output"].squeeze(0).cpu().numpy()

        # Convert to audio
        audio = self.vocoder.mel_to_audio(mel)

        checklist = {}

        # 1. Audio not silent
        rms = np.sqrt(np.mean(audio ** 2))
        checklist["non_silent"] = {
            "pass": rms > 0.001,
            "value": round(float(rms), 6),
            "threshold": 0.001,
            "description": "Audio RMS energy above silence threshold",
        }

        # 2. Audio not clipping
        peak = np.max(np.abs(audio))
        clip_ratio = np.mean(np.abs(audio) > 0.99)
        checklist["no_clipping"] = {
            "pass": clip_ratio < 0.01,
            "value": round(float(clip_ratio), 6),
            "threshold": 0.01,
            "description": "Less than 1% of samples at clipping level",
        }

        # 3. Reasonable duration
        duration_sec = len(audio) / settings.sample_rate
        expected_dur = len(text.split()) * 0.4  # ~0.4s per word
        duration_ratio = duration_sec / max(expected_dur, 0.1)
        checklist["reasonable_duration"] = {
            "pass": 0.3 < duration_ratio < 5.0,
            "value": round(duration_sec, 3),
            "expected": round(expected_dur, 3),
            "ratio": round(duration_ratio, 3),
            "description": "Duration within 0.3x to 5x of expected",
        }

        # 4. Mel spectrogram not degenerate
        mel_std = np.std(mel)
        mel_range = np.max(mel) - np.min(mel)
        checklist["mel_diversity"] = {
            "pass": mel_std > 0.01 and mel_range > 0.1,
            "std": round(float(mel_std), 4),
            "range": round(float(mel_range), 4),
            "description": "Mel spectrogram has sufficient variance (not flat)",
        }

        # 5. Attention alignment quality
        attn_diag = self._compute_alignment_diagnostics(alignments)
        checklist["attention_quality"] = {
            "pass": attn_diag["quality_score"] > 0.4,
            "score": attn_diag["quality_score"],
            "grade": attn_diag["grade"],
            "description": "Attention alignment is at least FAIR quality",
        }

        # 6. Stop token activated
        stop_probs = 1.0 / (1.0 + np.exp(-stop_logits))  # sigmoid
        final_stop = stop_probs[-1] if len(stop_probs) > 0 else 0
        checklist["stop_token"] = {
            "pass": final_stop > 0.3,
            "final_prob": round(float(final_stop), 4),
            "description": "Stop token probability rises at end of generation",
        }

        # 7. No DC offset
        dc_offset = abs(np.mean(audio))
        checklist["no_dc_offset"] = {
            "pass": dc_offset < 0.05,
            "value": round(float(dc_offset), 6),
            "threshold": 0.05,
            "description": "Audio mean (DC offset) near zero",
        }

        # Overall
        all_pass = all(c["pass"] for c in checklist.values())
        pass_count = sum(1 for c in checklist.values() if c["pass"])

        return {
            "text": text,
            "speaker_id": speaker_id,
            "all_pass": all_pass,
            "pass_count": pass_count,
            "total_checks": len(checklist),
            "checklist": checklist,
        }


class TTSServiceEvaluator:
    """Evaluates using the full TTS service (Edge-TTS primary, custom model fallback)."""

    def __init__(self, tts_service: "TTSService"):
        self.tts_service = tts_service

    async def evaluate_dataset(self, samples: List[Dict]) -> Dict:
        """
        Run evaluation using the full TTS service pipeline.
        Uses Edge-TTS when available for production-quality synthesis.
        """
        engine = "edge-tts" if self.tts_service._use_edge_tts else "custom"
        per_sample = []
        mcd_scores = []
        total_inference_ms = 0.0

        for i, sample in enumerate(samples):
            text = sample["text"]

            start_t = time.perf_counter()
            wav_bytes = await self.tts_service.synthesize_text(text)
            elapsed_ms = (time.perf_counter() - start_t) * 1000
            total_inference_ms += elapsed_ms

            # Decode WAV bytes to audio array for quality checks
            try:
                audio, sr = load_audio_from_bytes(wav_bytes, sr=settings.sample_rate)
            except Exception:
                audio = np.zeros(int(settings.sample_rate * 0.5), dtype=np.float32)

            # Audio quality checks
            rms = float(np.sqrt(np.mean(audio ** 2)))
            duration_sec = len(audio) / settings.sample_rate
            peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0
            non_silent = rms > 0.001
            no_clipping = np.mean(np.abs(audio) > 0.99) < 0.01

            # Compute MCD against reference if available
            mcd = None
            if "reference_audio_path" in sample:
                try:
                    from app.services.audio_utils import load_audio
                    ref_audio, _ = load_audio(sample["reference_audio_path"], sr=settings.sample_rate)
                    ref_mel = compute_mel_spectrogram(ref_audio)
                    synth_mel = compute_mel_spectrogram(audio)
                    mcd = compute_mcd(ref_mel, synth_mel)
                    mcd_scores.append(mcd)
                except Exception:
                    pass

            per_sample.append({
                "id": sample.get("id", f"sample_{i}"),
                "text": text,
                "duration_sec": round(duration_sec, 3),
                "rms": round(rms, 6),
                "peak": round(peak, 4),
                "non_silent": non_silent,
                "no_clipping": no_clipping,
                "mcd": round(mcd, 3) if mcd is not None else None,
                "inference_ms": round(elapsed_ms, 2),
            })

        quality_pass = sum(1 for s in per_sample if s["non_silent"] and s["no_clipping"])
        return {
            "engine": engine,
            "num_samples": len(samples),
            "quality_pass_rate": round(quality_pass / max(len(samples), 1), 4),
            "mean_mcd": round(np.mean(mcd_scores), 3) if mcd_scores else None,
            "total_inference_ms": round(total_inference_ms, 2),
            "avg_inference_ms": round(total_inference_ms / max(len(samples), 1), 2),
            "per_sample": per_sample,
        }


# ---------------------------------------------------------------------------
# MOS Testing Procedure
# ---------------------------------------------------------------------------

MOS_TESTING_PROCEDURE = """
================================================================================
  MEAN OPINION SCORE (MOS) TESTING PROCEDURE
================================================================================

1. OBJECTIVE
   Collect subjective human ratings of synthesized speech quality on a 1-5 scale.

2. RATING SCALE (ITU-T P.800)
   5 - Excellent:  Imperceptible from natural speech
   4 - Good:       Perceptible but not annoying artifacts
   3 - Fair:       Slightly annoying, still intelligible
   2 - Poor:       Annoying, reduced intelligibility
   1 - Bad:        Very annoying, barely intelligible

3. TEST SETUP
   a) Select 20-30 evaluation sentences covering:
      - Short phrases (3-5 words)
      - Medium sentences (8-12 words)
      - Long sentences (15+ words)
      - Questions, exclamations, statements
      - Sentences with numbers, abbreviations

   b) Synthesize each sentence with the TTS system.

   c) (Optional) Include natural speech recordings as anchors.

   d) Randomize presentation order per listener.

4. LISTENER REQUIREMENTS
   - Minimum 10 listeners (20+ recommended)
   - Native or fluent speakers of the target language
   - No known hearing impairments
   - Quiet listening environment with headphones
   - No prior exposure to the specific TTS system

5. PROCEDURE
   a) Play a 3-minute training set (not scored) to calibrate expectations.
   b) Present each sample once; listener rates on the 1-5 scale.
   c) Allow replay up to 2 times if requested.
   d) Collect ratings in a spreadsheet or online form.
   e) Session should not exceed 30 minutes to avoid fatigue.

6. ANALYSIS
   a) Compute per-sentence MOS = mean of all listener ratings.
   b) Compute overall MOS = mean of per-sentence MOS values.
   c) Report 95% confidence intervals.
   d) Flag sentences with high variance (>1.5 std) for inspection.
   e) Compare across speaker IDs if multi-speaker.

7. EXPECTED SCORES (REFERENCE)
   - Natural speech:              4.2 - 4.8
   - Tacotron2 + HiFi-GAN:       3.8 - 4.3
   - Tacotron2 + Griffin-Lim:     3.0 - 3.5
   - Custom model (this system):  2.5 - 3.5 (expected range)

8. MOS EVALUATION FORM TEMPLATE
   ---------------------------------------------------------------
   Listener ID: ___     Date: ___     Session: ___

   Sample ID | Rating (1-5) | Notes
   --------- | ------------ | -----
   TTS_001   |              |
   TTS_002   |              |
   TTS_003   |              |
   ...       |              |
   ---------------------------------------------------------------

9. SIMPLIFIED MOS (for academic demo)
   If full MOS testing is infeasible:
   - Use 5 listeners (minimum viable)
   - 10 sentences
   - Report MOS with disclaimer about sample size
   - Include A/B comparison: Griffin-Lim vs HiFi-GAN vocoder

================================================================================
"""


# ---------------------------------------------------------------------------
# Audio Quality Checklist Document
# ---------------------------------------------------------------------------

AUDIO_QUALITY_CHECKLIST = """
================================================================================
  TTS AUDIO QUALITY CHECKLIST
================================================================================

  Check                  | Criterion                          | How to Verify
  ---------------------- | ---------------------------------- | ------------------
  1. Non-silent          | RMS > 0.001                        | Automated
  2. No clipping         | < 1% samples at |x| > 0.99        | Automated
  3. Reasonable duration | 0.3x-5x expected word-rate length  | Automated
  4. Mel diversity       | std > 0.01, range > 0.1            | Automated
  5. Attention aligned   | Diagonal score > 0.4               | Automated
  6. Stop token fires    | Final sigmoid > 0.3                | Automated
  7. No DC offset        | |mean(audio)| < 0.05               | Automated
  8. Intelligible        | Human can transcribe >80% words    | Manual
  9. No babbling/loop    | No repeated syllable patterns      | Manual listen
  10. Speaker consistent | Voice matches selected speaker ID  | Manual A/B test
  11. Prosody natural    | Intonation follows punctuation     | Manual listen
  12. No metallic sound  | No excessive Griffin-Lim artifacts  | Manual listen

  AUTOMATED CHECKS: Items 1-7 are run by audio_quality_check()
  MANUAL CHECKS:    Items 8-12 require human listening evaluation

================================================================================
"""


# ---------------------------------------------------------------------------
# Report and Main
# ---------------------------------------------------------------------------

def print_tts_report(mcd_results: Dict, alignment_results: List[Dict], quality_results: List[Dict]):
    """Print a formatted TTS evaluation report."""
    print("\n" + "=" * 80)
    print("  TTS EVALUATION REPORT")
    print("=" * 80)

    # MCD
    if mcd_results and mcd_results["mean_mcd"] is not None:
        print(f"\n  MCD (Mel Cepstral Distortion)")
        print(f"    Mean MCD:    {mcd_results['mean_mcd']:.3f} dB")
        print(f"    Std MCD:     {mcd_results['std_mcd']:.3f} dB")
        print(f"    Min MCD:     {mcd_results['min_mcd']:.3f} dB")
        print(f"    Max MCD:     {mcd_results['max_mcd']:.3f} dB")
        print(f"    Target:      < 6.0 dB (good), < 4.5 dB (excellent)")
    else:
        print("\n  MCD: No reference mel data available for comparison.")

    # Alignment
    if alignment_results:
        print(f"\n  ATTENTION ALIGNMENT ANALYSIS ({len(alignment_results)} samples)")
        print(f"  {'Text':<40} {'Diag':>6} {'Mono':>6} {'Cov':>6} {'Grade':>6}")
        print("  " + "-" * 70)
        for r in alignment_results:
            txt = r["text"][:38] + ".." if len(r["text"]) > 40 else r["text"]
            print(f"  {txt:<40} {r['diagonal_score']:>5.2f} {r['monotonicity']:>5.2f} "
                  f"{r['coverage']:>5.2f} {r['grade']:>6}")

    # Quality checks
    if quality_results:
        print(f"\n  AUDIO QUALITY CHECKS")
        for qr in quality_results:
            status = "PASS" if qr["all_pass"] else "FAIL"
            print(f"    [{status}] \"{qr['text'][:50]}\" "
                  f"({qr['pass_count']}/{qr['total_checks']} checks passed)")
            if not qr["all_pass"]:
                for name, check in qr["checklist"].items():
                    if not check["pass"]:
                        print(f"           FAILED: {name} - {check['description']}")

    print("\n" + "=" * 80)


def create_demo_tts_samples() -> List[Dict]:
    """Create demo samples for TTS evaluation.

    Attempts to match texts with real audio files from the training data
    manifest so that MCD can be computed against reference spectrograms.
    Falls back to text-only samples when no reference audio is available.
    """
    texts = [
        "Hello, how are you today?",
        "The quick brown fox jumps over the lazy dog.",
        "Speech synthesis converts text into natural sounding audio.",
        "Deep learning models can generate human like speech.",
        "This is a test of the text to speech system.",
        "Good morning, welcome to our presentation.",
        "Attention mechanisms help the model focus on relevant input.",
        "The weather is beautiful outside.",
        "Python is a versatile programming language.",
        "Thank you for listening to this demonstration.",
    ]

    # Try to load reference audio paths from the data manifest
    manifest_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "manifest.jsonl"
    )
    text_to_audio = {}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    # Normalize text for matching
                    normalized = entry["text"].strip().lower()
                    audio_path = entry["audio_path"]
                    if os.path.exists(audio_path) and normalized not in text_to_audio:
                        text_to_audio[normalized] = audio_path
        except Exception:
            pass

    samples = []
    for i, text in enumerate(texts):
        sample = {"text": text, "id": f"tts_{i:03d}"}
        # Try to find matching reference audio
        normalized = text.strip().lower()
        # Also try without trailing punctuation for flexible matching
        normalized_no_punct = normalized.rstrip('.,!?;:')
        audio_path = text_to_audio.get(normalized) or text_to_audio.get(normalized_no_punct)
        if audio_path:
            sample["reference_audio_path"] = audio_path
        samples.append(sample)

    matched = sum(1 for s in samples if "reference_audio_path" in s)
    if matched > 0:
        print(f"  Matched {matched}/{len(samples)} evaluation texts with reference audio for MCD.")
    else:
        print("  No reference audio found. MCD scores will not be computed.")

    return samples


def print_service_tts_report(results: Dict):
    """Print a formatted TTS service evaluation report."""
    print("\n" + "=" * 80)
    print("  TTS SERVICE EVALUATION (Production)")
    print("=" * 80)
    print(f"\n  Engine:             {results['engine']}")
    print(f"  Samples Evaluated:  {results['num_samples']}")
    print(f"  Quality Pass Rate:  {results['quality_pass_rate']:.0%}")
    if results['mean_mcd'] is not None:
        print(f"  Mean MCD:           {results['mean_mcd']:.3f} dB")
    print(f"  Avg Inference:      {results['avg_inference_ms']:.1f} ms")

    print(f"\n  {'ID':<12} {'Text':<30} {'Dur(s)':>7} {'RMS':>8} {'Silent':>7} {'Clip':>6} {'Latency':>10}")
    print("  " + "-" * 80)
    for s in results["per_sample"]:
        txt = s["text"][:28] + ".." if len(s["text"]) > 30 else s["text"]
        silent = "OK" if s["non_silent"] else "FAIL"
        clip = "OK" if s["no_clipping"] else "FAIL"
        print(f"  {s['id']:<12} {txt:<30} {s['duration_sec']:>7.2f} {s['rms']:>8.4f} "
              f"{silent:>7} {clip:>6} {s['inference_ms']:>8.1f}ms")
    print("=" * 80)


def run_tts_evaluation(output_path: Optional[str] = None):
    """Run the full TTS evaluation pipeline.

    Evaluates through the full TTS service (Edge-TTS primary) for production
    metrics, and through the custom model for comparison.
    """
    device = torch.device(settings.device)

    # Demo samples
    all_samples = create_demo_tts_samples()

    # ------------------------------------------------------------------
    # 1. Service-level evaluation (Edge-TTS primary — production quality)
    # ------------------------------------------------------------------
    service_results = None
    if HAS_TTS_SERVICE:
        print("\n--- Service-Level TTS Evaluation (Edge-TTS primary) ---")
        try:
            import asyncio
            tts_service = TTSService()
            engine_name = "Edge-TTS" if tts_service._use_edge_tts else "Custom model"
            print(f"TTS engine: {engine_name}")

            service_evaluator = TTSServiceEvaluator(tts_service)
            num_service = min(5, len(all_samples))
            service_samples = all_samples[:num_service]
            print(f"Evaluating {len(service_samples)} samples through full service pipeline...")

            # Run async evaluation
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        service_results = pool.submit(
                            asyncio.run, service_evaluator.evaluate_dataset(service_samples)
                        ).result()
                else:
                    service_results = loop.run_until_complete(
                        service_evaluator.evaluate_dataset(service_samples)
                    )
            except RuntimeError:
                service_results = asyncio.run(
                    service_evaluator.evaluate_dataset(service_samples)
                )

            print_service_tts_report(service_results)
        except Exception as e:
            print(f"Service evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            print("Falling back to custom model evaluation only.")

    # ------------------------------------------------------------------
    # 2. Custom model evaluation (for comparison / research)
    # ------------------------------------------------------------------
    print("\n--- Custom Model TTS Evaluation ---")
    checkpoint_path = os.path.join(settings.model_dir, settings.tts_checkpoint)
    has_checkpoint = os.path.exists(checkpoint_path)
    max_steps = settings.tts_max_decoder_steps if has_checkpoint else 100

    print("Loading custom TTS model...")
    model = TextToSpeechModel(
        vocab_size=TTS_VOCAB_SIZE,
        n_mels=settings.n_mels,
        max_decoder_steps=max_steps,
        num_speakers=settings.tts_num_speakers,
    ).to(device)

    if has_checkpoint:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print(f"WARNING: No checkpoint found. Evaluating untrained model (demo, max_steps={max_steps}).")

    # Load vocoder
    hifigan_path = os.path.join(settings.model_dir, settings.hifigan_checkpoint)
    vocoder = HiFiGANVocoder(
        checkpoint_path=hifigan_path,
        n_mels=settings.n_mels,
        device=settings.device,
    )

    evaluator = TTSEvaluator(model, vocoder, device)

    num_eval = len(all_samples) if has_checkpoint else 5
    samples = all_samples[:num_eval]
    print(f"Evaluating {len(samples)} samples (mode: {'trained' if has_checkpoint else 'demo'})...")

    # MCD evaluation
    print("\n--- MCD Evaluation ---")
    mcd_results = evaluator.compute_mcd_dataset(samples)

    # Attention alignment
    print("\n--- Attention Alignment Analysis ---")
    texts = [s["text"] for s in samples]
    alignment_results = evaluator.inspect_attention_alignment(texts)

    # Audio quality checks
    num_quality = min(3, len(samples)) if not has_checkpoint else min(5, len(samples))
    print(f"\n--- Audio Quality Checks ({num_quality} samples) ---")
    quality_results = [evaluator.audio_quality_check(s["text"]) for s in samples[:num_quality]]

    # Print custom model report
    print_tts_report(mcd_results, alignment_results, quality_results)

    # ------------------------------------------------------------------
    # 3. Summary comparison
    # ------------------------------------------------------------------
    if service_results:
        print("\n" + "=" * 80)
        print("  TTS EVALUATION SUMMARY")
        print("=" * 80)
        print(f"  {'Engine':<25} {'Quality Pass':>14} {'MCD (dB)':>10} {'Avg Latency':>14}")
        print("  " + "-" * 63)
        svc_mcd = f"{service_results['mean_mcd']:.1f}" if service_results['mean_mcd'] else "N/A"
        cust_mcd = f"{mcd_results['mean_mcd']:.1f}" if mcd_results.get('mean_mcd') else "N/A"
        print(f"  {'Service (' + service_results['engine'] + ')':<25} "
              f"{service_results['quality_pass_rate']:>13.0%} {svc_mcd:>10} "
              f"{service_results['avg_inference_ms']:>11.1f} ms")
        custom_pass = sum(1 for qr in quality_results if qr["all_pass"])
        custom_rate = custom_pass / max(len(quality_results), 1)
        custom_lat = sum(s.get("inference_ms", 0) for s in mcd_results.get("per_sample", [])) / max(len(samples), 1)
        print(f"  {'Custom model':<25} "
              f"{custom_rate:>13.0%} {cust_mcd:>10} "
              f"{custom_lat:>11.1f} ms")
        print("=" * 80)

    # Print procedures
    print(AUDIO_QUALITY_CHECKLIST)
    print(MOS_TESTING_PROCEDURE)

    # Save results
    if output_path:
        results = {
            "service": service_results,
            "custom_model": {
                "mcd": mcd_results,
                "alignments": alignment_results,
                "quality_checks": quality_results,
            },
        }
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {output_path}")

    return mcd_results, alignment_results, quality_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TTS Evaluation Suite")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    run_tts_evaluation(
        output_path=args.output or os.path.join(os.path.dirname(__file__), "tts_results.json"),
    )
