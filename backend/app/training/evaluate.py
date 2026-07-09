"""
Evaluation metrics: WER, CER, MCD, and benchmarking.
"""

import time
import numpy as np
from typing import List


def edit_distance(ref: List[str], hyp: List[str]) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[n][m]


def compute_wer(references: List[str], hypotheses: List[str]) -> float:
    """
    Compute Word Error Rate (WER).
    WER = (S + D + I) / N where S=substitutions, D=deletions, I=insertions, N=reference words
    """
    total_errors = 0
    total_words = 0

    for ref, hyp in zip(references, hypotheses):
        ref_words = ref.strip().lower().split()
        hyp_words = hyp.strip().lower().split()
        total_errors += edit_distance(ref_words, hyp_words)
        total_words += len(ref_words)

    return total_errors / max(total_words, 1)


def compute_cer(references: List[str], hypotheses: List[str]) -> float:
    """
    Compute Character Error Rate (CER).
    """
    total_errors = 0
    total_chars = 0

    for ref, hyp in zip(references, hypotheses):
        ref_chars = list(ref.strip().lower())
        hyp_chars = list(hyp.strip().lower())
        total_errors += edit_distance(ref_chars, hyp_chars)
        total_chars += len(ref_chars)

    return total_errors / max(total_chars, 1)


def compute_mcd(reference_mel: np.ndarray, synthesized_mel: np.ndarray) -> float:
    """
    Compute Mel Cepstral Distortion (MCD) between reference and synthesized mel spectrograms.
    Lower MCD = better quality. Typical values: 4-8 dB.
    """
    # Align lengths
    min_len = min(reference_mel.shape[1], synthesized_mel.shape[1])
    ref = reference_mel[:, :min_len]
    syn = synthesized_mel[:, :min_len]

    # MCD formula
    diff = ref - syn
    mcd = np.mean(np.sqrt(2 * np.sum(diff ** 2, axis=0)))
    mcd *= (10.0 / np.log(10))

    return mcd


def benchmark_inference(model, test_input, device, num_runs: int = 50) -> dict:
    """
    Benchmark model inference latency.
    Returns dict with mean, std, min, max latency in milliseconds.
    """
    import torch

    model.eval()
    latencies = []

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            if isinstance(test_input, tuple):
                _ = model(*[t.to(device) for t in test_input])
            else:
                _ = model(test_input.to(device))

    # Benchmark
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()

            start = time.perf_counter()

            if isinstance(test_input, tuple):
                _ = model(*[t.to(device) for t in test_input])
            else:
                _ = model(test_input.to(device))

            if device.type == 'cuda':
                torch.cuda.synchronize()

            latencies.append((time.perf_counter() - start) * 1000)

    return {
        "mean_ms": np.mean(latencies),
        "std_ms": np.std(latencies),
        "min_ms": np.min(latencies),
        "max_ms": np.max(latencies),
        "p95_ms": np.percentile(latencies, 95),
        "num_runs": num_runs,
    }


def generate_evaluation_report(stt_results: dict, tts_results: dict) -> str:
    """Generate a text evaluation report."""
    report = []
    report.append("=" * 60)
    report.append("EVALUATION REPORT - STT-TTS System")
    report.append("=" * 60)

    if stt_results:
        report.append("\n--- Speech-to-Text Results ---")
        report.append(f"Word Error Rate (WER):      {stt_results.get('wer', 'N/A'):.2%}")
        report.append(f"Character Error Rate (CER): {stt_results.get('cer', 'N/A'):.2%}")
        if 'latency' in stt_results:
            lat = stt_results['latency']
            report.append(f"Inference Latency:          {lat['mean_ms']:.1f}ms (std: {lat['std_ms']:.1f}ms)")

    if tts_results:
        report.append("\n--- Text-to-Speech Results ---")
        report.append(f"Mel Cepstral Distortion:    {tts_results.get('mcd', 'N/A'):.2f} dB")
        if 'latency' in tts_results:
            lat = tts_results['latency']
            report.append(f"Inference Latency:          {lat['mean_ms']:.1f}ms (std: {lat['std_ms']:.1f}ms)")

    report.append("\n" + "=" * 60)
    return "\n".join(report)
