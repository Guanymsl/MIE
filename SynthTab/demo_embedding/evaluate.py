import os
import torch
import amt_tools.tools as tools

from amt_tools.evaluate import ComboEvaluator, LossWrapper, MultipitchEvaluator, TablatureEvaluator, SoftmaxAccuracy, validate
from amt_tools.features import CQT
from amt_tools.transcribe import ComboEstimator, TablatureWrapper, StackedMultiPitchCollapser

from SynthTab.demo_embedding.EGDB import EGDB
from SynthTab.demo_embedding.GuitarSet import GuitarSet
from SynthTab.demo_embedding.IDMT_SMT_Guitar import IDMT_SMT_Guitar

model_path = None
assert model_path is not None, 'Please specify the path to the model to evaluate'

sample_rate = 22050
hop_length = 512
reset_data = False
gpu_id = 1
seed = 505

tools.seed_everything(seed)

device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')

model = torch.load(model_path, map_location=device)
model.change_device(device)
model.eval()

validation_estimator = ComboEstimator([
    TablatureWrapper(profile=model.profile),
    StackedMultiPitchCollapser(profile=model.profile),
])

validation_evaluator = ComboEvaluator([
    LossWrapper(),
    MultipitchEvaluator(),
    TablatureEvaluator(profile=model.profile),
    SoftmaxAccuracy(),
])

data_proc = CQT(
    sample_rate=sample_rate,
    hop_length=hop_length,
    n_bins=192,
    bins_per_octave=24,
)

dataset_base_dir = None
assert dataset_base_dir is not None, 'Please specify the base directory of the datasets'
gset_base_dir = os.path.join(dataset_base_dir, 'GuitarSet')
idmt_base_dir = os.path.join(dataset_base_dir, 'IDMT-SMT-GUITAR-dataset')
egdb_base_dir = os.path.join(dataset_base_dir, 'EGDB')

cache_dir = os.path.join('.', 'generated', 'cached_data')

train_splits = GuitarSet.available_splits()
test_splits = [train_splits.pop()]
val_splits = [train_splits.pop()]

gset_test = GuitarSet(
    base_dir=gset_base_dir, splits=['09'], hop_length=hop_length, sample_rate=sample_rate,
    num_frames=None, data_proc=data_proc, profile=model.profile, store_data=False,
    reset_data=reset_data, save_loc=cache_dir, seed=seed,
)

idmt_test = IDMT_SMT_Guitar(
    base_dir=idmt_base_dir, splits=['licks_test'], hop_length=hop_length, sample_rate=sample_rate,
    num_frames=None, data_proc=data_proc, profile=model.profile, store_data=False,
    reset_data=reset_data, save_loc=cache_dir,
)

egdb_test = EGDB(
    base_dir=egdb_base_dir, splits=['DI_test'], hop_length=hop_length, sample_rate=sample_rate,
    num_frames=None, data_proc=data_proc, profile=model.profile, store_data=False,
    reset_data=reset_data, save_loc=cache_dir,
)

gset_results = validate(model, gset_test, evaluator=validation_evaluator, estimator=validation_estimator)
print(f'Results on GuitarSet: Multi Pitch F1: {float(gset_results["multi_pitch"]["f1-score"]) * 100}, Tablature F1: {float(gset_results["tablature"]["f1-score"]) * 100}')
validation_evaluator.reset_results()

idmt_results = validate(model, idmt_test, evaluator=validation_evaluator, estimator=validation_estimator)
print(f'Results on IDMT-SMT-Guitar: Multi Pitch F1: {float(idmt_results["multi_pitch"]["f1-score"]) * 100}, Tablature F1: {float(idmt_results["tablature"]["f1-score"]) * 100}')
validation_evaluator.reset_results()

egdb_results = validate(model, egdb_test, evaluator=validation_evaluator, estimator=validation_estimator)
print(f'Results on EGDB: Multi Pitch F1: {float(egdb_results["multi_pitch"]["f1-score"]) * 100}, Tablature F1: {float(egdb_results["tablature"]["f1-score"]) * 100}')
validation_evaluator.reset_results()
