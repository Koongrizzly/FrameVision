"""Pure timestamp-based phrase selection for Kinetic Lyrics."""
from .lyric_visibility import active_words


def phrase_at(words, t, segments, mode, count):
    active = active_words(words, t)
    if not active:
        return [], []
    # Split at every segment boundary, including overlaps: no carryover from
    # another effect or another independently assigned section.
    lo, hi = float('-inf'), float('inf')
    for seg in segments:
        for key in ('start', 'end'):
            boundary = float(seg.get(key, 0))
            if boundary <= t:
                lo = max(lo, boundary)
            else:
                hi = min(hi, boundary)
    line = int(active[0].get('line', 0))
    candidates = sorted((x for x in words if int(x.get('line', 0)) == line
                         and not x.get('hidden') and str(x.get('w', '')).strip()
                         and float(x['t1']) > max(lo, float(x['t0']))
                         and float(x['t0']) < hi), key=lambda x: float(x['t0']))
    # Break long lines and long pauses into compact compositions.
    groups = []
    for word in candidates:
        if (not groups or len(groups[-1]) >= count or
                float(word['t0']) - float(groups[-1][-1]['t1']) > .65):
            groups.append([])
        groups[-1].append(word)
    for group in groups:
        if any(x is active[0] for x in group):
            shown = [i for i, x in enumerate(group) if
                     (float(x['t0']) <= t if mode == 'Phrase build' else any(x is a for a in active))]
            return group, shown
    return [], []
