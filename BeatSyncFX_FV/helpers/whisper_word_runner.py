"""Offline word transcription, executed only in a child interpreter."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--audio', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', required=True)
    p.add_argument('--compute-type', required=True)
    a = p.parse_args()
    from faster_whisper import WhisperModel
    model = WhisperModel(a.model, device=a.device, compute_type=a.compute_type, local_files_only=True)
    segments, _ = model.transcribe(a.audio, beam_size=5, word_timestamps=True,
                                   condition_on_previous_text=False, vad_filter=False)
    rows = []
    for i, segment in enumerate(segments):
        for word in segment.words or []:
            if word.word.strip():
                rows.append(dict(w=word.word.strip(), t0=round(word.start,3), t1=round(word.end,3), line=i))
    if not rows:
        raise RuntimeError('No timed lyrics recognized. Try a vocal stem.')
    out = Path(a.output)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    tmp.replace(out)


if __name__ == '__main__':
    main()
