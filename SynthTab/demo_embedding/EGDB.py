import os
import random
import gdown
import librosa
import mido
import amt_tools.tools as tools
import numpy as np

from amt_tools.datasets import TranscriptionDataset

def load_stacked_notes_midi(midi_path):
    open_tuning = list(librosa.note_to_midi(tools.DEFAULT_GUITAR_TUNING))

    stacked_notes = [tools.notes_to_stacked_notes([], [], p) for p in open_tuning]
    stacked_notes = {k : v for d in stacked_notes for k, v in d.items()}

    midi = mido.MidiFile(midi_path)

    time = 0
    events = []
    for message in midi:
        time += message.time
        if 'note' in message.type:
            string_idx = 5 - message.channel
            onset = message.velocity > 0 if message.type == 'note_on' else False

            event = dict(
                time=time,
                pitch=message.note,
                onset=onset,
                string=string_idx,
            )
            events.append(event)

    for i, event in enumerate(events):
        if not event['onset']:
            continue

        pitch = event['pitch']
        onset = event['time']
        string_idx = event['string']
        offset = next(n for n in events[i + 1:] if n['string'] == event['string'] or n is events[-1])['time']

        pitches, intervals = stacked_notes.pop(open_tuning[string_idx])
        pitches = np.append(pitches, pitch)
        intervals = np.append(intervals, [[onset, offset]], axis=0)

        stacked_notes.update(tools.notes_to_stacked_notes(pitches, intervals, open_tuning[string_idx]))

    stacked_notes = {librosa.midi_to_note(i) : stacked_notes[i] for i in sorted(stacked_notes.keys())}
    return stacked_notes

class EGDB(TranscriptionDataset):
    def __init__(
        self,
        base_dir=None, splits=None, hop_length=512, sample_rate=44100,
        data_proc=None, profile=None, num_frames=None, audio_norm=-1,
        reset_data=False, store_data=True, save_data=True, save_loc=None,
        seed=0,
    ):

        super().__init__(
            base_dir, splits, hop_length, sample_rate,
            data_proc, profile, num_frames, audio_norm,
            False, reset_data, store_data, save_data,
            save_loc, seed,
        )

    def get_tracks(self, _split):
        if len(_split.split('_')) == 2:
            type, set = _split.split('_')
            tracks = [os.path.join(type, str(t + 1)) for t in range(240)]
            rng1 = random.Random(505)
            rng1.shuffle(tracks)

            if set == 'train':
                tracks = tracks[:-48]
                tracks.remove('DI/165')

            elif set == 'val':
                tracks = tracks[-48:-24]

            elif set == 'test':
                tracks = tracks[-24:]
                tracks.remove('DI/104')
                tracks.remove('DI/105')
                tracks.remove('DI/166')

        else:
            tracks = [os.path.join(_split, str(t + 1)) for t in range(240)]

        print(tracks)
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
            midi_path = self.get_midi_path(track)

            stacked_notes = load_stacked_notes_midi(midi_path)
            stacked_multi_pitch = tools.stacked_notes_to_stacked_multi_pitch(stacked_notes, times, self.profile)
            tablature = tools.stacked_multi_pitch_to_tablature(stacked_multi_pitch, self.profile)
            multi_pitch = tools.stacked_multi_pitch_to_multi_pitch(stacked_multi_pitch)

            data.update({
                tools.KEY_FS: fs,
                tools.KEY_AUDIO: audio,
                tools.KEY_TABLATURE: tablature,
                tools.KEY_MULTIPITCH: multi_pitch,
            })

            if self.save_data:
                gt_path = self.get_gt_dir(track)
                os.makedirs(os.path.dirname(gt_path), exist_ok=True)
                tools.save_dict_npz(gt_path, data)

        return data

    def get_wav_path(self, track):
        amp_dir, n = os.path.dirname(track), os.path.basename(track)
        wav_path = os.path.join(self.base_dir, f'audio_{amp_dir}', f'{n}.wav')
        return wav_path

    def get_midi_path(self, track):
        midi_path = os.path.join(self.base_dir, 'audio_label', f'{os.path.basename(track)}.midi')
        return midi_path

    @staticmethod
    def available_splits():
        splits = ['DI', 'Ftwin', 'JCjazz', 'Marshall', 'Mesa', 'Plexi', 'DI_train', 'DI_val', 'DI_test']
        return splits

    @staticmethod
    def download(save_dir):
        TranscriptionDataset.download(save_dir)
        url = 'https://drive.google.com/drive/folders/1h9DrB4dk4QstgjNaHh7lL7IMeKdYw82_'
        gdown.download_folder(url, output=save_dir, quiet=True, use_cookies=False, remaining_ok=True)
        tools.change_base_dir(save_dir, os.path.join(save_dir, 'EGDB'))
