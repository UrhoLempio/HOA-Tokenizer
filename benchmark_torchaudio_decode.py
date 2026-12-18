"""Benchmark Torchaudio WAV decoding for a source file and its first four channels.

Examples:
    python benchmark_torchaudio_decode.py path/to/audio.wav
    python benchmark_torchaudio_decode.py path/to/shard.tar --member audio.wav

The benchmark reads WAV data into memory before timing, matching the decode
portion of the WebDataset loader and excluding shard/disk access time.
"""

import argparse
import io
import statistics
import tarfile
import time
import wave
from pathlib import Path
from typing import Callable


def read_wav_bytes(path: Path, member_name: str | None) -> tuple[bytes, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")

    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as archive:
            wav_members = [
                member
                for member in archive.getmembers()
                if member.isfile() and member.name.lower().endswith(".wav")
            ]
            if member_name is not None:
                selected = next(
                    (member for member in wav_members if member.name == member_name),
                    None,
                )
                if selected is None:
                    raise FileNotFoundError(
                        f"WAV member {member_name!r} was not found in {path}"
                    )
            else:
                if not wav_members:
                    raise FileNotFoundError(f"No WAV files found in {path}")
                selected = wav_members[0]

            extracted = archive.extractfile(selected)
            if extracted is None:
                raise OSError(f"Could not read WAV member {selected.name!r}")
            with extracted:
                return extracted.read(), f"{path}::{selected.name}"

    if member_name is not None:
        raise ValueError("--member can only be used when the input is a tar archive")
    if path.suffix.lower() != ".wav":
        raise ValueError(f"Input must be a WAV file or tar archive: {path}")
    return path.read_bytes(), str(path)


def make_first_four_channel_wav(wav_bytes: bytes) -> tuple[bytes, int, int, int]:
    """Create a PCM WAV containing the source's first four channels."""
    output = io.BytesIO()
    with wave.open(io.BytesIO(wav_bytes), "rb") as source:
        channels = source.getnchannels()
        if channels < 4:
            raise ValueError(f"Expected at least 4 channels, found {channels}")
        if source.getcomptype() != "NONE":
            raise ValueError(
                f"Expected uncompressed PCM WAV, found {source.getcomptype()!r}"
            )

        sample_width = source.getsampwidth()
        frame_rate = source.getframerate()
        frame_size = channels * sample_width
        selected_frame_size = 4 * sample_width

        with wave.open(output, "wb") as subset:
            subset.setnchannels(4)
            subset.setsampwidth(sample_width)
            subset.setframerate(frame_rate)

            while True:
                frames = source.readframes(8192)
                if not frames:
                    break
                if len(frames) % frame_size:
                    raise ValueError("WAV data ends with an incomplete audio frame")
                first_four = b"".join(
                    frames[offset : offset + selected_frame_size]
                    for offset in range(0, len(frames), frame_size)
                )
                subset.writeframesraw(first_four)

        return output.getvalue(), channels, frame_rate, source.getnframes()


def measure(
    operations: list[tuple[str, Callable[[], None]]],
    warmup: int,
    iterations: int,
) -> dict[str, list[float]]:
    for _, operation in operations:
        for _ in range(warmup):
            operation()

    timings = {name: [] for name, _ in operations}
    for iteration in range(iterations):
        ordered_operations = operations if iteration % 2 == 0 else list(reversed(operations))
        for name, operation in ordered_operations:
            start = time.perf_counter()
            operation()
            timings[name].append(time.perf_counter() - start)
    return timings


def print_results(timings: dict[str, list[float]], source_channels: int) -> None:
    medians = {}
    print("\nDecode timings (milliseconds; median is most useful for comparison):")
    for name, samples in timings.items():
        milliseconds = [sample * 1000 for sample in samples]
        medians[name] = statistics.median(milliseconds)
        print(
            f"  {name}: median={medians[name]:.2f}, "
            f"mean={statistics.mean(milliseconds):.2f}, "
            f"min={min(milliseconds):.2f}, max={max(milliseconds):.2f}"
        )

    full_decode = medians[f"{source_channels}ch decode then slice to 4"]
    four_channel_decode = medians["4ch WAV decode"]
    saved_ms = full_decode - four_channel_decode
    if four_channel_decode > 0:
        speedup = full_decode / four_channel_decode
        print(
            f"\n4ch WAV decode vs {source_channels}ch decode-and-slice: "
            f"{speedup:.2f}x speedup, {saved_ms:.2f} ms "
            f"({saved_ms / full_decode * 100:.1f}% less decode time)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A WAV file or a tar shard containing WAVs")
    parser.add_argument(
        "--member",
        help="Exact WAV member name to benchmark when input is a tar archive "
        "(defaults to the first WAV member)",
    )
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up runs per case (default: 3)")
    parser.add_argument(
        "--iterations", type=int, default=20, help="Timed runs per case (default: 20)"
    )
    args = parser.parse_args()

    if args.warmup < 0:
        parser.error("--warmup must be zero or greater")
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")

    import torchaudio

    source_bytes, source_name = read_wav_bytes(args.input, args.member)
    four_channel_bytes, channels, sample_rate, frames = make_first_four_channel_wav(
        source_bytes
    )
    print(
        f"Source: {source_name}\n"
        f"Audio: {channels} channels, {sample_rate} Hz, "
        f"{frames} frames ({frames / sample_rate:.2f} s)\n"
        f"Warm-up: {args.warmup}; iterations: {args.iterations}"
    )

    def decode_full() -> None:
        audio, _ = torchaudio.load(io.BytesIO(source_bytes))
        del audio

    def decode_and_slice() -> None:
        audio, _ = torchaudio.load(io.BytesIO(source_bytes))
        audio = audio[:4, :]
        del audio

    def decode_four_channels() -> None:
        audio, _ = torchaudio.load(io.BytesIO(four_channel_bytes))
        del audio

    timings = measure(
        [
            (f"{channels}ch full decode", decode_full),
            (f"{channels}ch decode then slice to 4", decode_and_slice),
            ("4ch WAV decode", decode_four_channels),
        ],
        warmup=args.warmup,
        iterations=args.iterations,
    )
    print_results(timings, channels)
    print(
        "\nThe 4-channel WAV is made from the same source by retaining its first "
        "four PCM channels. Timing excludes tar and disk reads."
    )


if __name__ == "__main__":
    main()
