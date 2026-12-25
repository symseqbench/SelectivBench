"""Input adapters for the context resolution experiments."""

import wave
from pathlib import Path

import numpy as np
import torch
from seqbench.dataset.shd_ssc import SpikingDataset
from seqbench.dataset.speech_commands import SpeechCommands


class SpeechWaveforms(SpeechCommands):
    """Use SeqBench's GSC splits and read the corpus's mono PCM WAV files directly."""

    def __getitem__(self, index):
        path = self.file_list[index]
        with wave.open(path, "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError(f"Expected mono 16-bit 16 kHz PCM in {path}")
            samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        label = self.labels.index(Path(path).parent.name)
        return torch.from_numpy(samples.astype(np.float32) / 32768).unsqueeze(0), label


class BinnedSpikes(SpikingDataset):
    """Accumulate spikes on the requested time grid, including the last occupied bin."""

    def __getitem__(self, index):
        # The pinned SeqBench loader uses the largest index as the tensor size,
        # so the last spike can be outside the allocated tensor.
        times = (self.firing_times[index] / (self.max_time / self.nb_steps)).astype(np.int64)
        channels = self.units_fired[index].astype(np.int64) // self.num_bins
        frames = np.zeros((times.max(initial=0) + 1, self.nb_units_binned), dtype=np.float32)
        np.add.at(frames, (times, channels), 1)
        return torch.from_numpy(frames), self.labels[index]


def context_input(mapping, split):
    params = mapping.base_params
    if mapping.base == "gsc" and params.get("return_raw"):
        subset = "training" if split == "train" else "testing"
        return SpeechWaveforms(params["base_dataset_path"], subset, return_raw=True)
    if mapping.base in ("shd", "ssc"):
        return BinnedSpikes(mapping.base, params["base_dataset_path"], split,
                            nb_steps=params["nb_steps"], max_time=params["max_time"],
                            num_bins=params["num_bins"])
    return None
