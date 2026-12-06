"""Where each part's kept frames start and end so no shot at a join is a sliver (clip3 joins.py, generalized)."""
from __future__ import annotations

MIN = 12                      # shortest shot allowed at either end of a part (0.5 s)
LOW, HIGH = 0.85, 1.22        # how much a part may be slowed or sped up to end on a cut
VERSION = 3


def plan_join(cuts: list[int], n: int, keep: int, lipsync: bool = False) -> dict:
    """{cuts, n, keep, a, b, hold, v, rate, clean}: use render frames [a, b), retimed to exactly keep frames.
    `cuts` are the detected cuts and tail cuts together. `clean` is False when no cut or end fits the rate band."""
    c = sorted(set(cuts))
    hold, clean = False, True
    if lipsync:
        # The mouth is on the audio: the timing stays, the head is never dropped, a sliver at the end is held.
        a = 0
        inner = [x for x in c if x > a]
        last = max([a] + [y for y in inner if y < keep])
        b, hold = (last, True) if keep - last < MIN and keep - last <= 8 else (keep, False)
    else:
        a = c[0] if c and c[0] < MIN else 0
        inner = [x for x in c if x > a]
        options = [x for x in inner + [n] if LOW <= (x - a) / keep <= HIGH
                   and (x == n or x - max([a] + [y for y in inner if y < x]) >= MIN)]
        clean = bool(options)
        b = min(options, key=lambda x: abs((x - a) / keep - 1)) if options else keep
        last = max([a] + [y for y in inner if y < b])
        if b - last < MIN and last > a:
            b = last
    return {'cuts': c, 'n': n, 'keep': keep, 'a': a, 'b': b, 'hold': hold, 'v': VERSION,
            'rate': 1.0 if hold else round((b - a) / keep, 3), 'clean': clean}
