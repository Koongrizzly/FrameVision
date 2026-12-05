"""CPU-only tests using synthetic metadata, never loading model tensors."""
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.minimax_music_clip import (
    MusicProject, _selected_generation_assets, _music_reference_payload,
    _subject_key, build_default_prompt, MusicShot,
)


class RotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def asset(self, name, mode, role='Character'):
        path = self.folder / (name + '.safetensors')
        kind = 'audio' if role == 'Audio' else 'image'
        meta = ({'format': 'grizzlymax-h3-refpack-v1', 'role': role,
                 'entries': json.dumps([{'kind': kind}])} if mode == 'refpacks' else
                {'refmod_meta': json.dumps({'kind': kind, 'name': name})})
        content = json.dumps({'__metadata__': meta}).encode()
        path.write_bytes(len(content).to_bytes(8, 'little') + content)
        return str(path)

    def project(self, mode, count=8):
        paths = [self.asset('person' + str(i), mode) for i in range(count)]
        project = MusicProject(reference_random_seed=713,
            randomize_reference_characters=True, single_character_reference_per_clip=True,
            use_generation_refpacks=mode == 'refpacks', use_generation_refmods=mode == 'refmods',
            generation_settings_snapshot={mode: list(paths)})
        project.subject_descriptions = {_subject_key(p): 'Identity ' + Path(p).stem for p in paths}
        return project, paths

    def test_fair_repeatable_pool_and_filters(self):
        for mode in ('refpacks', 'refmods'):
            with self.subTest(mode=mode):
                project, pool = self.project(mode)
                selections = [_selected_generation_assets(project, SimpleNamespace(index=i))[1] for i in range(1, 17)]
                self.assertTrue(all(len(p) == 1 for p in selections))
                self.assertEqual(set(pool), {p[0] for p in selections[:8]})
                self.assertEqual(set(pool), {p[0] for p in selections[8:]})
                for i in reversed(range(1, 17)):
                    self.assertEqual(selections[i-1], _selected_generation_assets(project, SimpleNamespace(index=i))[1])
                restored = MusicProject(**json.loads(json.dumps(asdict(project))))
                self.assertEqual(selections[6], _selected_generation_assets(restored, SimpleNamespace(index=7))[1])
                project.generation_reference_disabled = {mode: [_subject_key(pool[0])]}
                project.generation_reference_removed = {mode: [_subject_key(pool[1])]}
                for i in range(1, 13):
                    chosen = _selected_generation_assets(project, SimpleNamespace(index=i))[1]
                    self.assertFalse(set(chosen) & set(pool[:2]))

    def test_payload_only_attaches_selected_identity_and_local_slots(self):
        for mode in ('refpacks', 'refmods'):
            project, pool = self.project(mode)
            audio = self.asset('voice', mode, 'Audio')
            project.generation_settings_snapshot[mode].append(audio)
            for i in range(1, 9):
                shot = SimpleNamespace(index=i, seed=42)
                prompt = '[REFERENCE IMAGES]\n\n[SUBJECTS]\n\n[SCENE DESCRIPTION]\nCast direction: <Subject 8> old automatic group\nDance.\n[overall_soundscape:]\n<Audio 1> is the locked song.'
                compiled, args = _music_reference_payload(project, prompt, [], shot)
                selected = _selected_generation_assets(project, shot)[1]
                flag = '--refpack' if mode == 'refpacks' else '--refmod'
                actual = [args[n+1] for n in range(len(args)) if args[n] == flag]
                self.assertEqual(actual, selected)
                self.assertEqual(len(actual), 2)
                self.assertIn('<Subject 1>', compiled)
                self.assertNotIn('<Subject 2>', compiled)
                self.assertNotIn('<Subject 8>', compiled)
                self.assertIn('<Audio 2> is the locked song', compiled)
                self.assertIn('is the featured character', compiled)
                for path in pool:
                    identity = 'Identity ' + Path(path).stem
                    self.assertEqual(identity in compiled, path in selected)

    def test_disabled_randomization_preserves_pool_and_pair_mode(self):
        for mode in ('refpacks', 'refmods'):
            project, paths = self.project(mode)
            project.randomize_reference_characters = False
            self.assertEqual(paths, _selected_generation_assets(project)[1])
            project.randomize_reference_characters = True
            project.single_character_reference_per_clip = False
            for i in range(1, 30):
                selected = _selected_generation_assets(project, SimpleNamespace(index=i))[1]
                self.assertIn(len(selected), (1, 2))
                self.assertEqual(len(selected), len(set(selected)))

    def test_bundle_and_supporting_role_rotation(self):
        project, pool = self.project('refpacks', 12)
        locations = [self.asset('room' + str(i), 'refpacks', 'Location') for i in range(3)]
        bundle = self.folder / 'cast.json'
        bundle.write_text(json.dumps({'format': 'grizzlymax-h3-bundle-v1',
                                      'packs': [Path(p).name for p in pool + locations]}))
        project.generation_settings_snapshot['refpacks'] = [str(bundle)]
        selected = [_selected_generation_assets(project, SimpleNamespace(index=i))[1] for i in range(1, 13)]
        self.assertTrue(all(len(paths) == 2 for paths in selected))
        self.assertEqual(set(pool), {p for paths in selected for p in paths if p in pool})
        self.assertEqual(set(locations), {p for paths in selected[:3] for p in paths if p in locations})

    def test_default_prompt_and_manual_invalid_subject(self):
        for mode in ('refpacks', 'refmods'):
            project, pool = self.project(mode)
            shot = MusicShot(index=3, edit_start=0, edit_end=5, frames=124,
                             generation_start=0, generation_end=124/24, trim_in=0)
            prompt = build_default_prompt(project, shot)
            compiled, args = _music_reference_payload(project, prompt, [], shot)
            self.assertIn('<Subject 1>', compiled)
            self.assertNotIn('<Subject 2>', compiled)
            chosen = _selected_generation_assets(project, shot)[1][0]
            self.assertIn(project.subject_descriptions[_subject_key(chosen)], prompt)
        project, _ = self.project('refpacks')
        with self.assertRaises(ValueError):
            _music_reference_payload(project, '[SCENE DESCRIPTION]\n<Subject 8> dances.', [], shot)


if __name__ == '__main__':
    unittest.main()
