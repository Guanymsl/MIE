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
from amt_tools.evaluate import ComboEvaluator, LossWrapper, MultipitchEvaluator, TablatureEvaluator, validate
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

os.environ.setdefault("PYNPUT_BACKEND", "dummy")
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(OUTPUT_DIR / "numba"))
sys.dont_write_bytecode = True

sys.modules.setdefault("tabcnn", tabcnn)

BATCH_SIZE = 32
MICROBATCH = 4
EPOCHS = 1000
CHECKPOINT_INTERVAL = 250
DATASETS = {
    "guitarset": (GuitarSet, "GuitarSet", (), "get_jams_path"),
    "idmt": (IDMT_SMT_Guitar, "IDMT-SMT-GUITAR-dataset", ("licks_train", "licks_val", "licks_test"), "get_xml_path"),
    "egdb": (EGDB, "EGDB", ("DI_train", "DI_val", "DI_test"), "get_midi_path"),
}
CHECKPOINTS = {
    "exp2": ("synthtab", "SynthTab-Pretrained.pt"),
    "exp3a": ("guitarset", "non_finetuned/GuitarSet.pt"),
    "exp3b": ("guitarset", "finetuned/GuitarSet.pt"),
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
    def __init__(self, output_dir):
        self.output_dir = output_dir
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

    def dataset(self, name, tracks, *, frames=None, cache=True):
        base = self.bases[name]
        cache_key = hashlib.sha256(os.fsencode(base)).hexdigest()[:16]
        loader = self.loaders[name](
            base_dir=str(base), splits=[], hop_length=512, sample_rate=22050,
            num_frames=frames, audio_norm=-1, data_proc=self.features, profile=self.profile,
            store_data=frames is not None, save_data=cache, save_loc=str(self.output_dir / "cache-rms" / cache_key), seed=0,
        )
        loader.tracks = list(tracks)
        if frames is not None:
            for track in loader.tracks:
                sample = loader.load(track)
                loader.data[track] = sample
                loader.calculate_feats(sample)
                audio = sample[self.tools.KEY_AUDIO]
                if len(audio) <= loader.seq_length:
                    sample[self.tools.KEY_AUDIO] = self.np.pad(audio, (0, loader.seq_length + 1 - len(audio)))
        return loader

    def prepare_data(self, name):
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
        
        if name == "guitarset":
            tracks = sorted(path.stem for path in (base / "annotation").glob("*.jams"))
            random.Random(505).shuffle(tracks)
            split = dict(zip(PARTITIONS, (tracks[:288], tracks[288:324], tracks[324:])))
        
        else:
            split = {part: probe.get_tracks(split_name) for part, split_name in zip(PARTITIONS, names)}
        
        all_tracks = [track for part in PARTITIONS for track in split[part]]
        verify_files(probe, label_method, all_tracks)
        return split

    def evaluator(self, model):
        evaluator = ComboEvaluator([
            LossWrapper(),
            MultipitchEvaluator(),
            TablatureEvaluator(profile=model.profile),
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

        self.tools.seed_everything(0)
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
            checkpoints=CHECKPOINT_INTERVAL, log_dir=str(attempt), val_set=validation_data, estimator=estimator,
            evaluator=recorder, **train_options,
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
            metrics = validate(model, self.dataset(target, test_tracks), evaluator, estimator)
            
            if exp in ("exp3a", "exp3b") and target == "guitarset":
                metadata["evaluation_scope"] = "The official checkpoint's GuitarSet holdout is unverified."
            
            output.mkdir(parents=True, exist_ok=True)
            write_json(summary_path, {**metadata, "metrics": metrics})
            print(
                f"{exp} {source} → {target}: tablature F1 {metrics['tablature']['f1-score']:.2%}, "
                f"multi-pitch F1 {metrics['multi_pitch']['f1-score']:.2%}", flush=True,
            )

    def run(self):
        weights = EMBEDDING / "pretrained_models"
        
        print(f"Device: {self.device}", flush=True)
        
        splits = {name: self.prepare_data(name) for name in DATASETS}
        for source, split in splits.items():
            checkpoint = self.train_exp1(source, split)
            self.evaluate("exp1", source, checkpoint, splits)
        
        for exp, (source, checkpoint_name) in CHECKPOINTS.items():
            self.evaluate(exp, source, weights / checkpoint_name, splits)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ExperimentRunner(OUTPUT_DIR).run()

if __name__ == "__main__":
    main()
