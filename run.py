import hashlib
import json
import os
import random
import sys
import torch
import numpy as np

from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from torch.utils.data import DataLoader
from amt_tools import tools
from amt_tools.features import CQT
from amt_tools.evaluate import ComboEvaluator, LossWrapper, MultipitchEvaluator, SoftmaxAccuracy, TablatureEvaluator, validate
from amt_tools.transcribe import ComboEstimator, StackedMultiPitchCollapser, TablatureWrapper

from SynthTab.demo_embedding.EGDB import EGDB
from SynthTab.demo_embedding.GuitarSet import GuitarSet
from SynthTab.demo_embedding.IDMT_SMT_Guitar import IDMT_SMT_Guitar
from SynthTab.demo_embedding import tabcnn
from SynthTab.demo_embedding.train import train

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EMBEDDING = ROOT / "SynthTab" / "demo_embedding"
OUTPUT_DIR = ROOT / "results"
RUN_RESULTS_DIR = OUTPUT_DIR / "aligned-idmt-demo"

os.environ.setdefault("PYNPUT_BACKEND", "dummy")
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(OUTPUT_DIR / "numba"))
sys.dont_write_bytecode = True

sys.modules.setdefault("tabcnn", tabcnn)

BATCH_SIZE = 32
MICROBATCH = 4
EPOCHS = 1000
CHECKPOINT_INTERVAL = 250
SEED = 505
DATASETS = {
    "guitarset": (
        GuitarSet, "GuitarSet", ([f"{i:02d}" for i in range(8)], ["08"], ["09"]), "get_jams_path",
    ),
    "idmt": (
        IDMT_SMT_Guitar, "IDMT-SMT-GUITAR-dataset", ("licks_train", "licks_val", "licks_test"), "get_xml_path",
    ),
    "egdb": (EGDB, "EGDB", ("DI_train", "DI_val", "DI_test"), "get_midi_path"),
}
CHECKPOINTS = {
    "exp2": {"synthtab": "SynthTab-Pretrained.pt"},
    "exp3a": {
        "guitarset": "non_finetuned/GuitarSet.pt",
        "idmt": "non_finetuned/IDMT.pt",
        "egdb": "non_finetuned/EGDB.pt",
    },
    "exp3b": {
        "guitarset": "finetuned/GuitarSet.pt",
        "idmt": "finetuned/IDMT.pt",
        "egdb": "finetuned/EGDB.pt",
    },
}
PARTITIONS = ("train", "validation", "test")

def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=float, allow_nan=False) + "\n")
    temporary.replace(path)

def checkpoint_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify_files(loader, label_method, tracks):
    for track in tracks:
        for get_path in (loader.get_wav_path, getattr(loader, label_method)):
            path = Path(get_path(track))

            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}")

class ExperimentRunner:
    def __init__(self, output_dir, *, idmt_split="demo"):
        self.output_dir = output_dir
        self.idmt_split = idmt_split
        self.np = np
        self.torch = torch
        self.tools = tools

        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")

        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")

        else:
            self.device = torch.device("cpu")

        self.features = CQT(sample_rate=22050, hop_length=512, n_bins=192, bins_per_octave=24)
        self.profile = tools.GuitarProfile(num_frets=19)
        self.bases = {}
        self.loaders = {}

    def dataset(self, name, tracks, *, frames=None, cache=True, profile=None):
        base = self.bases[name]
        cache_key = hashlib.sha256(os.fsencode(base)).hexdigest()[:16]
        loader = self.loaders[name](
            base_dir=str(base), splits=[], hop_length=512, sample_rate=22050,
            num_frames=frames, audio_norm=-1, data_proc=self.features, profile=profile or self.profile,
            store_data=frames is not None, save_data=cache,
            save_loc=str(OUTPUT_DIR / "cache-rms" / cache_key), seed=SEED,
        )
        loader.tracks = list(tracks)

        if frames is not None:
            for track in loader.tracks:
                sample = loader.load(track)
                loader.data[track] = sample
                loader.calculate_feats(sample)
                audio = sample[self.tools.KEY_AUDIO]

                if len(audio) <= loader.seq_length:
                    sample[self.tools.KEY_AUDIO] = self.np.pad(
                        audio, (0, loader.seq_length + 1 - len(audio)),
                    )

        return loader

    def prepare_data(self, name, *, saved_split=None):
        loader, directory, names, label_method = DATASETS[name]
        base = DATA_DIR / directory
        self.bases[name] = base
        self.loaders[name] = loader

        if not base.is_dir():
            base.parent.mkdir(parents=True, exist_ok=True)

            with TemporaryDirectory(prefix=f".{name}-", dir=base.parent) as temporary:
                staged = Path(temporary) / directory
                loader.download(str(staged))
                staged.rename(base)

        probe = self.dataset(name, [], cache=False)

        if saved_split is not None:
            split = {part: saved_split[part] for part in PARTITIONS}

        elif name == "guitarset":
            split = {
                part: [track for group in groups for track in probe.get_tracks(group)]
                for part, groups in zip(PARTITIONS, names)
            }

        elif name == "idmt" and self.idmt_split == "paper":
            tracks = sorted({track for group in names for track in probe.get_tracks(group)})
            random.Random(SEED).shuffle(tracks)
            train_end = round(len(tracks) * 10 / 12)
            validation_end = round(len(tracks) * 11 / 12)
            split = dict(zip(PARTITIONS, (
                tracks[:train_end], tracks[train_end:validation_end], tracks[validation_end:],
            )))

        else:
            split = {part: probe.get_tracks(split_name) for part, split_name in zip(PARTITIONS, names)}

        all_tracks = [track for part in PARTITIONS for track in split[part]]

        if any(not tracks for tracks in split.values()) or len(set(all_tracks)) != len(all_tracks):
            raise ValueError(f"{name} must have nonempty, disjoint splits")

        verify_files(probe, label_method, all_tracks)
        return split

    def evaluator(self, model):
        evaluator = ComboEvaluator([
            LossWrapper(),
            MultipitchEvaluator(),
            TablatureEvaluator(profile=model.profile),
            SoftmaxAccuracy(),
        ])

        estimator = ComboEstimator([
            TablatureWrapper(profile=model.profile),
            StackedMultiPitchCollapser(profile=model.profile),
        ])

        return evaluator, estimator

    def train_exp1(self, name, split):
        output = self.output_dir / "exp1" / name / "training"

        output.mkdir(parents=True, exist_ok=True)

        summary_path = output / "summary.json"
        metadata = {
            "data": str(self.bases[name]), "split": split, "audio_norm": "rms",
            "epochs": EPOCHS, "batch_size": BATCH_SIZE, "microbatch": MICROBATCH,
            "seed": SEED, "checkpoint_interval": CHECKPOINT_INTERVAL,
        }

        if summary_path.is_file():
            previous = json.loads(summary_path.read_text())
            checkpoint = output / previous["checkpoint"]

            if (
                all(previous.get(key) == value for key, value in metadata.items())
                and checkpoint.is_file()
                and checkpoint_hash(checkpoint) == previous["checkpoint_sha256"]
            ):
                print(f"Exp. 1 {name}: reusing {checkpoint}", flush=True)
                return checkpoint

        train_options = {}

        if MICROBATCH is not None:
            train_options["microbatch"] = MICROBATCH

        validation = []

        class ValidationRecorder(ComboEvaluator):
            def finalize(self, writer, step=0):
                validation.append({"step": step, "metrics": self.average_results()})
                super().finalize(writer, step)

        self.tools.seed_everything(SEED)
        model = tabcnn.TabCNN(192, self.profile, model_complexity=1)
        model.change_device(self.device)
        model.iter = 0

        training_data = self.dataset(name, split["train"], frames=500)
        validation_data = self.dataset(name, split["validation"])
        batches = DataLoader(training_data, batch_size=BATCH_SIZE, shuffle=True)

        evaluator, estimator = self.evaluator(model)
        recorder = ValidationRecorder(evaluator.evaluators)
        attempt = Path(mkdtemp(prefix="models-", dir=output))

        optimizer = self.torch.optim.Adadelta(model.parameters(), lr=1.0)
        train(
            model, batches, optimizer, epochs=EPOCHS,
            checkpoints=CHECKPOINT_INTERVAL, log_dir=str(attempt), val_set=validation_data,
            estimator=estimator, evaluator=recorder, **train_options,
        )
        best = max(validation, key=lambda item: item["metrics"]["tablature"]["f1-score"])

        checkpoint = attempt / f"{self.tools.PYT_MODEL}-{best['step']}.{self.tools.PYT_EXT}"
        write_json(output / "summary.json", {
            **metadata, "checkpoint": str(checkpoint.relative_to(output)),
            "checkpoint_sha256": checkpoint_hash(checkpoint), "validation": validation,
            "selected_step": best["step"],
        })

        return checkpoint

    def evaluate(self, exp, source, checkpoint, splits):
        digest = checkpoint_hash(checkpoint)

        model = None
        for target, split in splits.items():
            test_tracks = split["test"]
            output = self.output_dir / exp / source / target
            summary_path = output / "summary.json"

            metadata = {
                "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
                "dataset": str(self.bases[target]), "test_tracks": test_tracks, "audio_norm": "rms",
            }

            if summary_path.is_file():
                previous = json.loads(summary_path.read_text())

                if all(previous.get(key) == value for key, value in metadata.items()):
                    print(f"{exp} {source} → {target}: existing result {summary_path}", flush=True)
                    continue

            if model is None:
                model = self.torch.load(checkpoint, map_location="cpu", weights_only=False)
                model.change_device(self.device)

            evaluator, estimator = self.evaluator(model)
            metrics = validate(
                model, self.dataset(target, test_tracks, profile=model.profile), evaluator, estimator,
            )

            if exp in ("exp3a", "exp3b") and target == source:
                metadata["evaluation_scope"] = "The official checkpoint's original holdout is unverified."

            output.mkdir(parents=True, exist_ok=True)
            write_json(summary_path, {**metadata, "metrics": metrics})
            print(
                f"{exp} {source} → {target}: tablature F1 {metrics['tablature']['f1-score']:.2%}, "
                f"multi-pitch F1 {metrics['multi_pitch']['f1-score']:.2%}", flush=True,
            )

    def run(self, *, exp3_only=False, split_manifest=None):
        weights = EMBEDDING / "pretrained_models"

        print(f"Device: {self.device}", flush=True)

        manifest = self.output_dir / "splits.json"
        source_manifest = split_manifest or manifest
        saved = None

        if split_manifest is not None or manifest.exists():
            saved = json.loads(source_manifest.read_text())

            if saved["idmt_split"] != self.idmt_split:
                raise ValueError(
                    f"IDMT mode differs from {source_manifest}; use the matching mode or a new output directory"
                )
        splits = {
            name: self.prepare_data(name, saved_split=saved["datasets"][name] if saved else None)
            for name in DATASETS
        }
        split_data = {"idmt_split": self.idmt_split, "datasets": splits}

        if manifest.exists():
            if json.loads(manifest.read_text()) != split_data:
                raise ValueError(f"Evaluation splits differ from {manifest}; use a new output directory")

        else:
            write_json(manifest, split_data)

        for name, split in splits.items():
            counts = ", ".join(f"{part}={len(tracks)}" for part, tracks in split.items())
            print(f"{name}: {counts}", flush=True)

        if not exp3_only:
            for source, split in splits.items():
                checkpoint = self.train_exp1(source, split)
                self.evaluate("exp1", source, checkpoint, splits)

        for exp, checkpoints in CHECKPOINTS.items():
            if exp3_only and exp == "exp2":
                continue

            for source, checkpoint_name in checkpoints.items():
                self.evaluate(exp, source, weights / checkpoint_name, splits)

def main():
    runner = ExperimentRunner(RUN_RESULTS_DIR)

    if runner.device.type != "cuda":
        raise SystemExit("CUDA is required for this run")

    RUN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runner.run()

if __name__ == "__main__":
    main()
