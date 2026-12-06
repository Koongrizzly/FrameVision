"""Durable, contiguous RelayVSR segment receipts. Never discard successful media."""
import hashlib
import json
from pathlib import Path
from runtime.fv_relayvsr.resources import atomic_json

PIPELINE_VERSION = 1


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(source, width, height, fps, frames, scale):
    stat = Path(source).stat()
    # Source stat and decoder pipeline version prevent accidental cross-job reuse.
    value = {'source': str(Path(source).resolve()), 'bytes': stat.st_size,
             'mtime_ns': stat.st_mtime_ns, 'width': width, 'height': height,
             'fps': str(fps), 'frames': frames, 'scale': scale, 'pipeline': PIPELINE_VERSION}
    return value, hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


class SegmentJournal:
    def __init__(self, work, specification):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.path = self.work / 'segments.json'
        self.data = {'identity': specification, 'completed': []}
        if self.path.is_file():
            self.data = json.loads(self.path.read_text(encoding='utf-8'))
            if self.data['identity'] != specification:
                raise RuntimeError('Recovery identity mismatch; refusing to reuse segments')
        else:
            atomic_json(self.path, self.data)

    def verify(self, probe):
        cursor = 0
        for item in self.data['completed']:
            path = (self.work / item['file']).resolve()
            if not path.is_relative_to(self.work.resolve()):
                raise ValueError('Recovery segment is outside the workspace')
            if item.get('sha256') and file_digest(path) != item['sha256']:
                raise ValueError('Recovery segment checksum mismatch')
            if item['start'] != cursor or item['end'] <= cursor or item['end'] > self.data['identity']['frames']:
                raise ValueError('Recovery segments are not contiguous')
            width, height, fps, frames = probe(path)
            spec = self.data['identity']
            if (width, height, str(fps), frames) != (
                    spec['width'] * spec['scale'], spec['height'] * spec['scale'],
                    spec['fps'], item['end'] - item['start']):
                raise ValueError('Recovery segment metadata mismatch')
            cursor = item['end']
        return cursor

    def commit(self, start, end, path, metrics):
        cursor = self.data['completed'][-1]['end'] if self.data['completed'] else 0
        if start != cursor or end > self.data['identity']['frames']:
            raise ValueError('Noncontiguous or oversized segment commit')
        relative = Path(path).resolve().relative_to(self.work.resolve())
        self.data['completed'].append({'start': start, 'end': end, 'file': str(relative),
                                       'sha256': file_digest(path), 'metrics': metrics})
        atomic_json(self.path, self.data)

    def paths(self):
        return [self.work / item['file'] for item in self.data['completed']]
