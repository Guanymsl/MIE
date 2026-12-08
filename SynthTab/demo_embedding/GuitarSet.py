import os
import random

from amt_tools import tools
from amt_tools.datasets.common import TranscriptionDataset
from mirdata.datasets import guitarset

class GuitarSet(TranscriptionDataset):
    def __init__(
        self,
        base_dir=None, splits=None, hop_length=512, sample_rate=44100,
        data_proc=None, profile=None, num_frames=None, audio_norm=-1,
        split_notes=False, reset_data=False, store_data=True, save_data=True,
        save_loc=None, seed=0,
    ):
        super().__init__(
            base_dir, splits, hop_length, sample_rate,
            data_proc, profile, num_frames, audio_norm,
            split_notes, reset_data, store_data, save_data,
            save_loc, seed,
        )

    def get_tracks(self, split):
        jams_dir = os.path.join(self.base_dir, 'annotation')
        jams_paths = os.listdir(jams_dir)
        
        rng1 = random.Random(505)
        rng1.shuffle(jams_paths)

        tracks = [os.path.splitext(path)[0] for path in jams_paths]
        split_start = int(split) * 36
        tracks = tracks[split_start : split_start + 36]

        return tracks

    def load(self, track):
        data = super().load(track)

        if not tools.query_dict(data, tools.KEY_AUDIO):
            wav_path = self.get_wav_path(track)
            audio, fs = tools.load_normalize_audio(
                wav_path,
                fs=self.sample_rate,
                norm=self.audio_norm,
            )

            times = self.data_proc.get_times(audio)
            jams_path = self.get_jams_path(track)
            stacked_notes = tools.load_stacked_notes_jams(jams_path)
            stacked_multi_pitch = tools.stacked_notes_to_stacked_multi_pitch(stacked_notes, times, self.profile)

            tablature = tools.stacked_multi_pitch_to_tablature(stacked_multi_pitch, self.profile)
            multi_pitch = tools.stacked_multi_pitch_to_multi_pitch(stacked_multi_pitch)

            data.update({
                tools.KEY_FS: fs,
                tools.KEY_AUDIO: audio,
                tools.KEY_TABLATURE: tablature,
                tools.KEY_MULTIPITCH: multi_pitch
            })

            if self.save_data:
                gt_path = self.get_gt_dir(track)
                tools.save_dict_npz(gt_path, data)

        return data

    def get_wav_path(self, track):
        wav_path = os.path.join(self.base_dir, 'audio_mono-mic', track + '_mic.' + tools.WAV_EXT)
        return wav_path

    def get_jams_path(self, track):
        jams_path = os.path.join(self.base_dir, 'annotation', f'{track}.{tools.JAMS_EXT}')
        return jams_path

    @staticmethod
    def available_splits():
        splits = ['00', '01', '02', '03', '04', '05', '06', '07', '08', '09']
        return splits

    @staticmethod
    def download(save_dir):
        TranscriptionDataset.download(save_dir)
        print(f'Downloading {GuitarSet.dataset_name()}')
        guitarset.Dataset(data_home=save_dir).download(force_overwrite=True, cleanup=True)
