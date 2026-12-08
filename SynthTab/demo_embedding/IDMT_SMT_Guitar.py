import os
import warnings
import librosa
import xmltodict
import amt_tools.tools as tools
import numpy as np

from amt_tools.datasets import TranscriptionDataset

def load_stacked_notes_xml(xml_path, absolute=False):
    with open(xml_path) as xml_file:
        xml = xmltodict.parse(xml_file.read())['instrumentRecording']

    if 'instrumentTuning' in xml['globalParameter']:
        open_tuning = [int(p) for p in xml['globalParameter']['instrumentTuning'].replace(',', ' ').split()]
    
    else:
        open_tuning = list(librosa.note_to_midi(tools.DEFAULT_GUITAR_TUNING))

    stacked_notes = [tools.notes_to_stacked_notes([], [], p) for p in open_tuning]
    stacked_notes = {k : v for d in stacked_notes for k, v in d.items()}

    notes = xml['transcription']['event']
    if isinstance(notes, dict):
        notes = [notes]

    for n in notes:
        string_idx = int(n['stringNumber']) - 1
        fret = int(n['fretNumber'])
        pitch = int(n['pitch'])
        onset = float(n['onsetSec'])
        offset = float(n['offsetSec'])

        if pitch != open_tuning[string_idx] + fret:
            warnings.warn('Note pitch not equal to nominal pitch of corresponding string and fret.', RuntimeWarning)
            print(f'File: {os.path.basename(xml_path)} | note {n}')

        pitches, intervals = stacked_notes.pop(open_tuning[string_idx])
        if absolute:
            pitches = np.append(pitches, pitch)
        
        else:
            pitches = np.append(pitches, open_tuning[string_idx] + fret)

        intervals = np.append(intervals, [[onset, offset]], axis=0)
        stacked_notes.update(tools.notes_to_stacked_notes(pitches, intervals, open_tuning[string_idx]))

    stacked_notes = {librosa.midi_to_note(i) : stacked_notes[i] for i in sorted(stacked_notes.keys())}
    return stacked_notes

class IDMT_SMT_Guitar(TranscriptionDataset):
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

    def get_tracks(self, split):
        isol_dir = os.path.join(self.base_dir, 'dataset1')
        lick_dir = os.path.join(self.base_dir, 'dataset2')
        piece_dir = os.path.join(self.base_dir, 'dataset3')

        if split == 'isolated_clean':
            tracks = os.listdir(os.path.join(lick_dir, 'audio'))
            tracks = [os.path.join('dataset2', t) for t in tracks if 'fret_0-20' in t]
            
            for dir in os.listdir(isol_dir):
                audio_dir = os.path.join(isol_dir, dir, 'audio')
                tracks += [os.path.join('dataset1', dir, t) for t in os.listdir(audio_dir)]
        
        elif split == 'isolated_techniques':
            tracks = os.listdir(os.path.join(lick_dir, 'audio'))
            tracks = [os.path.join('dataset2', t) for t in tracks if 'fret_0-20' not in t and 'Lick' not in t]

        elif split == 'licks_train':
            tracks = os.listdir(os.path.join(lick_dir, 'audio'))
            tracks = [os.path.join('dataset2', t) for t in tracks if (('Lick' in t) and ('Lick8' not in t) and ('Lick10' not in t))]
        
        elif split == 'licks_val':
            tracks = os.listdir(os.path.join(lick_dir, 'audio'))
            tracks = [os.path.join('dataset2', t) for t in tracks if 'Lick10' in t]
        
        elif split == 'licks_test':
            tracks = os.listdir(os.path.join(lick_dir, 'audio'))
            tracks = [os.path.join('dataset2', t) for t in tracks if 'Lick8' in t]

        elif split == 'pieces':
            tracks = [os.path.join('dataset3', t) for t in os.listdir(os.path.join(piece_dir, 'audio'))]
            tracks.remove('dataset3/nocturneNr2.wav')

        tracks = sorted([os.path.splitext(t)[0] for t in tracks])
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
            xml_path = self.get_xml_path(track)
            stacked_notes_tab = load_stacked_notes_xml(xml_path)
            stacked_multi_pitch_tab = tools.stacked_notes_to_stacked_multi_pitch(stacked_notes_tab, times, self.profile)

            tablature = tools.stacked_multi_pitch_to_tablature(stacked_multi_pitch_tab, self.profile)
            stacked_notes_mpe = load_stacked_notes_xml(xml_path, True)

            stacked_multi_pitch_mpe = tools.stacked_notes_to_stacked_multi_pitch(stacked_notes_mpe, times, self.profile)
            multi_pitch = tools.stacked_multi_pitch_to_multi_pitch(stacked_multi_pitch_mpe)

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
        section_dir, file_name = os.path.dirname(track), os.path.basename(track)
        wav_path = os.path.join(self.base_dir, section_dir, 'audio', f'{file_name}.wav')
        return wav_path

    def get_xml_path(self, track):
        section_dir, file_name = os.path.dirname(track), os.path.basename(track)

        if 'Lick11' in file_name:
            file_name += 'VSBHD'

        xml_path = os.path.join(self.base_dir, section_dir, 'annotation', f'{file_name}.xml')
        return xml_path

    @staticmethod
    def available_splits():
        splits = ['isolated_clean', 'isolated_techniques', 'licks', 'pieces', 'licks_train', 'licks_val', 'licks_test']
        return splits

    @classmethod
    def dataset_name(cls):
        tag = super().dataset_name().replace('_', '-')
        return tag

    @staticmethod
    def download(save_dir):
        TranscriptionDataset.download(save_dir)
        url = 'https://zenodo.org/record/7544110/files/IDMT-SMT-GUITAR_V2.zip'
        zip_path = os.path.join(save_dir, os.path.basename(url))

        tools.stream_url_resource(url, zip_path, 1000 * 1024)
        tools.unzip_and_remove(zip_path)
        tools.change_base_dir(save_dir, os.path.join(save_dir, 'IDMT-SMT-GUITAR_V2'))

if __name__ == '__main__':
    tmp = IDMT_SMT_Guitar(base_dir='/Users/yizhong/Documents/gits/guitar-tab/IDMT-SMT-GUITAR-dataset')
