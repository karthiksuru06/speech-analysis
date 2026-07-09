"""
Phase 6 - Performance Benchmarking Suite
Inference latency, throughput, GPU vs CPU comparison, and memory profiling.
"""

import os
import sys
import gc
import json
import time
import torch
import numpy as np
from typing import Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.models.stt_model import SpeechToTextModel, VOCAB_SIZE
from app.models.tts_model import TextToSpeechModel, TTS_VOCAB_SIZE, text_to_sequence
from app.models.vocoder import GriffinLimVocoder
from app.config import settings


# ---------------------------------------------------------------------------
# Inference Latency Measurement
# ---------------------------------------------------------------------------

class LatencyBenchmark:
    """Measure inference latency for STT and TTS models."""

    def __init__(self, device: torch.device):
        self.device = device

    def benchmark_stt(
        self,
        model: SpeechToTextModel,
        durations_sec: list = [1, 3, 5, 10],
        num_runs: int = 30,
        warmup_runs: int = 5,
    ) -> Dict:
        """
        Benchmark STT inference latency at different audio durations.
        Returns latency stats per duration bucket.
        """
        model.eval()
        results = {}

        for dur in durations_sec:
            time_steps = int(dur * settings.sample_rate / settings.hop_length)
            mel = torch.randn(1, settings.n_mels, time_steps).to(self.device)
            lengths = torch.tensor([time_steps], device=self.device)

            # Warmup
            with torch.no_grad():
                for _ in range(warmup_runs):
                    model(mel, lengths)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()

            # Measure
            latencies = []
            with torch.no_grad():
                for _ in range(num_runs):
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    logits, _ = model(mel, lengths)
                    _ = model.greedy_decode(logits)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    latencies.append((time.perf_counter() - start) * 1000)

            results[f"{dur}s"] = {
                "mean_ms": round(np.mean(latencies), 2),
                "std_ms": round(np.std(latencies), 2),
                "min_ms": round(np.min(latencies), 2),
                "max_ms": round(np.max(latencies), 2),
                "p50_ms": round(np.percentile(latencies, 50), 2),
                "p95_ms": round(np.percentile(latencies, 95), 2),
                "p99_ms": round(np.percentile(latencies, 99), 2),
                "rtf": round(np.mean(latencies) / (dur * 1000), 4),  # Real-time factor
            }

        return results

    def benchmark_tts(
        self,
        model: TextToSpeechModel,
        texts: list = None,
        num_runs: int = 10,
        warmup_runs: int = 3,
    ) -> Dict:
        """
        Benchmark TTS inference latency at different text lengths.
        Returns latency stats per text length bucket.
        """
        if texts is None:
            texts = [
                ("short", "Hello world"),
                ("medium", "The quick brown fox jumps over the lazy dog near the river"),
                ("long", "Speech synthesis is the artificial production of human speech "
                         "a computer system used for this purpose is called a speech synthesizer"),
            ]

        model.eval()
        results = {}

        for label, text in texts:
            seq = text_to_sequence(text.lower())
            text_tensor = torch.LongTensor(seq).unsqueeze(0).to(self.device)
            text_lengths = torch.tensor([len(seq)], device=self.device)

            # Warmup
            with torch.no_grad():
                for _ in range(warmup_runs):
                    model.synthesize(text_tensor, text_lengths)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()

            # Measure
            latencies = []
            mel_frames = []
            with torch.no_grad():
                for _ in range(num_runs):
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    output = model.synthesize(text_tensor, text_lengths)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    latencies.append((time.perf_counter() - start) * 1000)
                    mel_frames.append(output["mel_postnet"].shape[2])

            avg_frames = np.mean(mel_frames)
            avg_audio_dur = avg_frames * settings.hop_length / settings.sample_rate

            results[label] = {
                "text_length": len(text),
                "seq_length": len(seq),
                "mean_ms": round(np.mean(latencies), 2),
                "std_ms": round(np.std(latencies), 2),
                "min_ms": round(np.min(latencies), 2),
                "max_ms": round(np.max(latencies), 2),
                "p95_ms": round(np.percentile(latencies, 95), 2),
                "avg_mel_frames": round(avg_frames, 1),
                "avg_audio_duration_sec": round(avg_audio_dur, 3),
                "rtf": round(np.mean(latencies) / max(avg_audio_dur * 1000, 1), 4),
            }

        return results

    def benchmark_vocoder(
        self,
        mel_lengths: list = [50, 100, 200, 400],
        num_runs: int = 20,
    ) -> Dict:
        """Benchmark Griffin-Lim vocoder latency."""
        vocoder = GriffinLimVocoder(
            n_fft=settings.n_fft,
            hop_length=settings.hop_length,
            n_mels=settings.n_mels,
            sample_rate=settings.sample_rate,
        )
        results = {}

        for length in mel_lengths:
            mel = np.random.randn(settings.n_mels, length).astype(np.float32)

            # Warmup
            for _ in range(2):
                vocoder.mel_to_audio(mel, denormalize=False)

            latencies = []
            for _ in range(num_runs):
                start = time.perf_counter()
                vocoder.mel_to_audio(mel, denormalize=False)
                latencies.append((time.perf_counter() - start) * 1000)

            audio_dur = length * settings.hop_length / settings.sample_rate
            results[f"{length}_frames"] = {
                "mean_ms": round(np.mean(latencies), 2),
                "std_ms": round(np.std(latencies), 2),
                "p95_ms": round(np.percentile(latencies, 95), 2),
                "audio_duration_sec": round(audio_dur, 3),
                "rtf": round(np.mean(latencies) / max(audio_dur * 1000, 1), 4),
            }

        return results


# ---------------------------------------------------------------------------
# Throughput Testing
# ---------------------------------------------------------------------------

class ThroughputBenchmark:
    """Measure throughput (samples per second) under load."""

    def __init__(self, device: torch.device):
        self.device = device

    def stt_throughput(
        self,
        model: SpeechToTextModel,
        batch_sizes: list = [1, 2, 4, 8],
        audio_duration_sec: float = 3.0,
        num_batches: int = 10,
    ) -> Dict:
        """Measure STT throughput at different batch sizes."""
        model.eval()
        time_steps = int(audio_duration_sec * settings.sample_rate / settings.hop_length)
        results = {}

        for bs in batch_sizes:
            mel = torch.randn(bs, settings.n_mels, time_steps).to(self.device)
            lengths = torch.full((bs,), time_steps, dtype=torch.long, device=self.device)

            # Warmup
            with torch.no_grad():
                for _ in range(3):
                    model(mel, lengths)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()

            total_time = 0
            with torch.no_grad():
                for _ in range(num_batches):
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    model(mel, lengths)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    total_time += time.perf_counter() - start

            total_samples = bs * num_batches
            throughput = total_samples / total_time
            audio_seconds_per_sec = throughput * audio_duration_sec

            results[f"batch_{bs}"] = {
                "batch_size": bs,
                "total_samples": total_samples,
                "total_time_sec": round(total_time, 3),
                "samples_per_sec": round(throughput, 2),
                "audio_seconds_per_sec": round(audio_seconds_per_sec, 2),
            }

        return results

    def tts_throughput(
        self,
        model: TextToSpeechModel,
        text: str = "Hello, this is a throughput test for the text to speech system.",
        num_requests: int = 20,
    ) -> Dict:
        """Measure TTS throughput (sequential requests)."""
        model.eval()
        seq = text_to_sequence(text.lower())
        text_tensor = torch.LongTensor(seq).unsqueeze(0).to(self.device)
        text_lengths = torch.tensor([len(seq)], device=self.device)

        # Warmup
        with torch.no_grad():
            for _ in range(3):
                model.synthesize(text_tensor, text_lengths)

        latencies = []
        with torch.no_grad():
            total_start = time.perf_counter()
            for _ in range(num_requests):
                start = time.perf_counter()
                model.synthesize(text_tensor, text_lengths)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                latencies.append((time.perf_counter() - start) * 1000)
            total_time = time.perf_counter() - total_start

        return {
            "num_requests": num_requests,
            "total_time_sec": round(total_time, 3),
            "requests_per_sec": round(num_requests / total_time, 2),
            "avg_latency_ms": round(np.mean(latencies), 2),
            "p95_latency_ms": round(np.percentile(latencies, 95), 2),
            "text_length": len(text),
        }


# ---------------------------------------------------------------------------
# GPU vs CPU Comparison
# ---------------------------------------------------------------------------

def gpu_vs_cpu_comparison(
    stt_runs: int = 20,
    tts_runs: int = 10,
) -> Dict:
    """
    Compare inference performance between GPU and CPU.
    Returns side-by-side latency comparison.
    """
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    results = {}

    for device in devices:
        device_name = "GPU" if device.type == "cuda" else "CPU"
        print(f"\n  Benchmarking on {device_name}...")

        # STT
        stt_model = SpeechToTextModel(
            n_mels=settings.n_mels,
            hidden_size=settings.stt_hidden_size,
            num_gru_layers=settings.stt_num_layers,
        ).to(device)
        stt_model.eval()

        bench = LatencyBenchmark(device)
        stt_lat = bench.benchmark_stt(stt_model, durations_sec=[3], num_runs=stt_runs)

        # TTS
        tts_model = TextToSpeechModel(
            vocab_size=TTS_VOCAB_SIZE,
            n_mels=settings.n_mels,
            max_decoder_steps=settings.tts_max_decoder_steps,
            num_speakers=settings.tts_num_speakers,
        ).to(device)
        tts_model.eval()

        tts_lat = bench.benchmark_tts(
            tts_model,
            texts=[("medium", "The quick brown fox jumps over the lazy dog")],
            num_runs=tts_runs,
        )

        results[device_name] = {
            "stt_3s_mean_ms": stt_lat["3s"]["mean_ms"],
            "stt_3s_p95_ms": stt_lat["3s"]["p95_ms"],
            "stt_rtf": stt_lat["3s"]["rtf"],
            "tts_medium_mean_ms": tts_lat["medium"]["mean_ms"],
            "tts_medium_p95_ms": tts_lat["medium"]["p95_ms"],
            "tts_rtf": tts_lat["medium"]["rtf"],
        }

        # Cleanup
        del stt_model, tts_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute speedup
    if "GPU" in results and "CPU" in results:
        results["speedup"] = {
            "stt": round(results["CPU"]["stt_3s_mean_ms"] / max(results["GPU"]["stt_3s_mean_ms"], 0.01), 2),
            "tts": round(results["CPU"]["tts_medium_mean_ms"] / max(results["GPU"]["tts_medium_mean_ms"], 0.01), 2),
        }

    return results


# ---------------------------------------------------------------------------
# Memory Profiling
# ---------------------------------------------------------------------------

def memory_profile(device_str: str = "cpu") -> Dict:
    """
    Profile memory usage for model loading and inference.
    Reports peak memory for STT and TTS separately.
    """
    device = torch.device(device_str)
    results = {}

    # --- STT Memory ---
    gc.collect()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        mem_before = torch.cuda.memory_allocated() / (1024 ** 2)
    else:
        import tracemalloc
        tracemalloc.start()

    stt_model = SpeechToTextModel(
        n_mels=settings.n_mels,
        hidden_size=settings.stt_hidden_size,
        num_gru_layers=settings.stt_num_layers,
    ).to(device)
    stt_model.eval()

    # Count parameters
    stt_params = sum(p.numel() for p in stt_model.parameters())
    stt_params_mb = sum(p.numel() * p.element_size() for p in stt_model.parameters()) / (1024 ** 2)

    if device.type == "cuda":
        model_mem = torch.cuda.memory_allocated() / (1024 ** 2) - mem_before
    else:
        current, peak = tracemalloc.get_traced_memory()
        model_mem = peak / (1024 ** 2)

    # Inference memory
    mel = torch.randn(1, settings.n_mels, 200).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        stt_model(mel)

    if device.type == "cuda":
        inference_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        _, inference_peak_bytes = tracemalloc.get_traced_memory()
        inference_peak = inference_peak_bytes / (1024 ** 2)
        tracemalloc.stop()

    results["stt"] = {
        "total_parameters": stt_params,
        "parameters_mb": round(stt_params_mb, 2),
        "model_memory_mb": round(model_mem, 2),
        "inference_peak_mb": round(inference_peak, 2),
    }

    del stt_model, mel
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- TTS Memory ---
    if device.type != "cuda":
        import tracemalloc
        tracemalloc.start()
    else:
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated() / (1024 ** 2)

    tts_model = TextToSpeechModel(
        vocab_size=TTS_VOCAB_SIZE,
        n_mels=settings.n_mels,
        max_decoder_steps=settings.tts_max_decoder_steps,
        num_speakers=settings.tts_num_speakers,
    ).to(device)
    tts_model.eval()

    tts_params = sum(p.numel() for p in tts_model.parameters())
    tts_params_mb = sum(p.numel() * p.element_size() for p in tts_model.parameters()) / (1024 ** 2)

    if device.type == "cuda":
        model_mem = torch.cuda.memory_allocated() / (1024 ** 2) - mem_before
    else:
        current, peak = tracemalloc.get_traced_memory()
        model_mem = peak / (1024 ** 2)

    # Inference memory
    seq = text_to_sequence("hello world test")
    text_tensor = torch.LongTensor(seq).unsqueeze(0).to(device)
    text_lengths = torch.tensor([len(seq)], device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        tts_model.synthesize(text_tensor, text_lengths)

    if device.type == "cuda":
        inference_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        _, inference_peak_bytes = tracemalloc.get_traced_memory()
        inference_peak = inference_peak_bytes / (1024 ** 2)
        tracemalloc.stop()

    results["tts"] = {
        "total_parameters": tts_params,
        "parameters_mb": round(tts_params_mb, 2),
        "model_memory_mb": round(model_mem, 2),
        "inference_peak_mb": round(inference_peak, 2),
    }

    del tts_model
    gc.collect()

    # --- Total ---
    results["total"] = {
        "total_parameters": results["stt"]["total_parameters"] + results["tts"]["total_parameters"],
        "total_parameters_mb": round(
            results["stt"]["parameters_mb"] + results["tts"]["parameters_mb"], 2
        ),
        "device": device_str,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }

    return results


# ---------------------------------------------------------------------------
# Report Printer
# ---------------------------------------------------------------------------

def print_benchmark_report(
    stt_latency: Dict,
    tts_latency: Dict,
    vocoder_latency: Dict,
    stt_throughput: Dict,
    tts_throughput: Dict,
    gpu_vs_cpu: Dict,
    memory: Dict,
):
    """Print comprehensive benchmark report."""
    print("\n" + "=" * 80)
    print("  PERFORMANCE BENCHMARK REPORT")
    print("=" * 80)

    # STT Latency
    print("\n  1. STT INFERENCE LATENCY")
    print(f"  {'Duration':<12} {'Mean':>10} {'P95':>10} {'P99':>10} {'RTF':>8}")
    print("  " + "-" * 55)
    for dur, stats in stt_latency.items():
        print(f"  {dur:<12} {stats['mean_ms']:>8.1f}ms {stats['p95_ms']:>8.1f}ms "
              f"{stats['p99_ms']:>8.1f}ms {stats['rtf']:>7.4f}")

    # TTS Latency
    print("\n  2. TTS INFERENCE LATENCY")
    print(f"  {'Text':<12} {'Chars':>6} {'Mean':>10} {'P95':>10} {'RTF':>8} {'Frames':>8}")
    print("  " + "-" * 65)
    for label, stats in tts_latency.items():
        print(f"  {label:<12} {stats['text_length']:>6} {stats['mean_ms']:>8.1f}ms "
              f"{stats['p95_ms']:>8.1f}ms {stats['rtf']:>7.4f} {stats['avg_mel_frames']:>7.0f}")

    # Vocoder Latency
    print("\n  3. VOCODER (GRIFFIN-LIM) LATENCY")
    print(f"  {'Mel Frames':<16} {'Mean':>10} {'P95':>10} {'Audio Dur':>10} {'RTF':>8}")
    print("  " + "-" * 60)
    for label, stats in vocoder_latency.items():
        print(f"  {label:<16} {stats['mean_ms']:>8.1f}ms {stats['p95_ms']:>8.1f}ms "
              f"{stats['audio_duration_sec']:>8.3f}s {stats['rtf']:>7.4f}")

    # Throughput
    print("\n  4. STT THROUGHPUT")
    print(f"  {'Batch':<10} {'Samples/s':>12} {'Audio s/s':>12}")
    print("  " + "-" * 38)
    for label, stats in stt_throughput.items():
        print(f"  {label:<10} {stats['samples_per_sec']:>10.1f} {stats['audio_seconds_per_sec']:>10.1f}")

    print(f"\n  5. TTS THROUGHPUT")
    print(f"  Requests/sec: {tts_throughput['requests_per_sec']:.1f}")
    print(f"  Avg latency:  {tts_throughput['avg_latency_ms']:.1f} ms")
    print(f"  P95 latency:  {tts_throughput['p95_latency_ms']:.1f} ms")

    # GPU vs CPU
    print("\n  6. GPU vs CPU COMPARISON")
    for device_name, stats in gpu_vs_cpu.items():
        if device_name == "speedup":
            print(f"\n  Speedup (GPU over CPU):")
            print(f"    STT: {stats['stt']:.1f}x")
            print(f"    TTS: {stats['tts']:.1f}x")
        else:
            print(f"\n  {device_name}:")
            print(f"    STT (3s audio): mean={stats['stt_3s_mean_ms']:.1f}ms  p95={stats['stt_3s_p95_ms']:.1f}ms  RTF={stats['stt_rtf']:.4f}")
            print(f"    TTS (medium):   mean={stats['tts_medium_mean_ms']:.1f}ms  p95={stats['tts_medium_p95_ms']:.1f}ms  RTF={stats['tts_rtf']:.4f}")

    # Memory
    print("\n  7. MEMORY PROFILE")
    for component in ["stt", "tts"]:
        m = memory[component]
        print(f"\n  {component.upper()}:")
        print(f"    Parameters:       {m['total_parameters']:,}")
        print(f"    Parameter Size:   {m['parameters_mb']:.2f} MB")
        print(f"    Model Memory:     {m['model_memory_mb']:.2f} MB")
        print(f"    Inference Peak:   {m['inference_peak_mb']:.2f} MB")

    total = memory["total"]
    print(f"\n  TOTAL:")
    print(f"    Parameters:       {total['total_parameters']:,}")
    print(f"    Parameter Size:   {total['total_parameters_mb']:.2f} MB")
    print(f"    Device:           {total['device']}")
    print(f"    CUDA Available:   {total['cuda_available']}")
    print(f"    CUDA Device:      {total['cuda_device']}")

    print("\n" + "=" * 80)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def run_benchmarks(output_path: Optional[str] = None):
    """Run the full performance benchmarking suite."""
    device = torch.device(settings.device)
    print(f"Running benchmarks on device: {device}")

    # Load models
    stt_model = SpeechToTextModel(
        n_mels=settings.n_mels,
        hidden_size=settings.stt_hidden_size,
        num_gru_layers=settings.stt_num_layers,
    ).to(device)
    stt_model.eval()

    tts_model = TextToSpeechModel(
        vocab_size=TTS_VOCAB_SIZE,
        n_mels=settings.n_mels,
        max_decoder_steps=settings.tts_max_decoder_steps,
        num_speakers=settings.tts_num_speakers,
    ).to(device)
    tts_model.eval()

    bench = LatencyBenchmark(device)
    tp_bench = ThroughputBenchmark(device)

    # 1. STT Latency
    print("\n--- STT Latency ---")
    stt_latency = bench.benchmark_stt(stt_model, durations_sec=[1, 3, 5, 10], num_runs=30)

    # 2. TTS Latency
    print("--- TTS Latency ---")
    tts_latency = bench.benchmark_tts(tts_model, num_runs=10)

    # 3. Vocoder Latency
    print("--- Vocoder Latency ---")
    vocoder_latency = bench.benchmark_vocoder(mel_lengths=[50, 100, 200, 400], num_runs=10)

    # 4. STT Throughput
    print("--- STT Throughput ---")
    stt_throughput = tp_bench.stt_throughput(stt_model, batch_sizes=[1, 2, 4], num_batches=10)

    # 5. TTS Throughput
    print("--- TTS Throughput ---")
    tts_throughput = tp_bench.tts_throughput(tts_model, num_requests=10)

    # 6. GPU vs CPU
    print("--- GPU vs CPU ---")
    gpu_cpu = gpu_vs_cpu_comparison(stt_runs=10, tts_runs=5)

    # 7. Memory Profile
    print("--- Memory Profile ---")
    memory = memory_profile(settings.device)

    # Print report
    print_benchmark_report(
        stt_latency, tts_latency, vocoder_latency,
        stt_throughput, tts_throughput, gpu_cpu, memory,
    )

    # Save results
    all_results = {
        "stt_latency": stt_latency,
        "tts_latency": tts_latency,
        "vocoder_latency": vocoder_latency,
        "stt_throughput": stt_throughput,
        "tts_throughput": tts_throughput,
        "gpu_vs_cpu": gpu_cpu,
        "memory": memory,
    }

    if output_path:
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Performance Benchmark Suite")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    run_benchmarks(
        output_path=args.output or os.path.join(os.path.dirname(__file__), "benchmark_results.json"),
    )
