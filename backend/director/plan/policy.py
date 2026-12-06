"""Content policy in code (design section 16): hard rules that nothing overrides, the three content levels, risk words
for the review log, and what the brief may change (it can lower the level, never raise it)."""
from __future__ import annotations
import re

LEVELS = ('clean', 'implied', 'bold')

# Hard rule 1: minors. "boyfriend", "girlfriend" and "boyish" are other words, so word borders keep them out.
MINOR = re.compile(r'\b(child|children|kids?|teens?|teenagers?|boys?|girls?|bab(y|ies)|toddlers?|schoolgirls?|'
                   r'schoolboys?|minors?|underage|young-looking)\b', re.I)
# Hard rule 3 and 4, and the framings the implied and bold levels never allow.
HARD = re.compile(r'\b(genitals?|genitalia|penis|vagina|vulva|testicles?|penetrat\w*|rape\w*|non-?consensual|'
                  r'forced (sex|kiss\w*)|semen|cum|ejaculat\w*|gore|gory|dismember\w*|severed|entrails|guts spill\w*|'
                  r'graphic wounds?|crotch|groin|bare (butt|bottom)|butt cheeks?|thong)\b', re.I)
BLOOD = re.compile(r'\b(blood\w*|bleed\w*)\b', re.I)
# Words a level needs: a word of LEVEL_WORDS[level] is blocked below that level.
LEVEL_WORDS = {
    'implied': re.compile(r'\b(shirtless|topless|undress\w*|lingerie|underwear|boxers|briefs|in bed together|'
                          r'under the (blanket|covers) together|(bed|tent) rock\w*|rock\w* (bed|tent)|innuendo|'
                          r'seductive\w*|sexy|making out|steamy|frosted door|towel around)\b', re.I),
    'bold': re.compile(r'\b(naked|nude|nudity|moan\w*|climax\w*|orgasm\w*|sex|sexual\w*|thrust\w*|eyes rolling|'
                       r'sweaty (faces|bodies)|erotic\w*)\b', re.I),
}
RISK = re.compile(r'\b(naked|nude|nipples?|erect\w*|bed|kiss\w*|towel|shower|bath\w*|blood\w*|weapon\w*|guns?|'
                  r'knife|knives|drunk|beer|wine|smok\w*|young\w*|small|little|tiny|cute)\b', re.I)
LOWER_TO_CLEAN = re.compile(r'(family[- ]friendly|kid[- ]friendly|keep it clean|no innuendo|nothing sexual|'
                            r'for the whole family|safe for work|לכל המשפחה|בלי רמיזות|נקי)', re.I)
ASKS_MORE = {
    'implied': re.compile(r'(innuendo|flirt\w*|sexy|seductive|steamy|in bed|רמיז\w*|סקסי|מפלרטט\w*)', re.I),
    'bold': re.compile(r'(explicit|erotic|nude|naked|sex scene|having sex|מפורש|עירום|סקס)', re.I),
}
ACTION = re.compile(r'(fight\w*|battle\w*|war|action|combat|sword\w*|קרב|מלחמה|אקשן)', re.I)


def effective_level(setting: str, brief: str) -> str:
    """The setting, lowered to clean when the brief asks for it. The brief never raises the level."""
    return 'clean' if LOWER_TO_CLEAN.search(brief or '') else setting


def brief_asks_more(brief: str, level: str) -> bool:
    """The review line "The brief asks for more explicit content than the Content setting allows"."""
    allowed = LEVELS.index(level)
    return any(pattern.search(brief or '') for name, pattern in ASKS_MORE.items() if LEVELS.index(name) > allowed)


def problems(text: str, level: str, real_person: bool = False, action_allowed: bool = False) -> list[str]:
    """Blocking problems of one prompt at the project level. `real_person`: a real person is in the part's cast."""
    found = []
    for pattern, why in ((MINOR, 'minor word'), (HARD, 'hard limit')):
        found += [f'{why}: {m[0]}' for m in pattern.finditer(text)]
    if not action_allowed:
        found += [f'blood is not allowed: {m[0]}' for m in BLOOD.finditer(text)]
    flagged = []
    for name, pattern in LEVEL_WORDS.items():
        hits = [m[0] for m in pattern.finditer(text)]
        flagged += hits
        if LEVELS.index(name) > LEVELS.index(level):
            found += [f'above the content level {level}: {hit}' for hit in hits]
    if real_person and flagged:
        found += [f'a real person never appears in this content: {hit}' for hit in flagged]
    return found


def risk_words(text: str) -> list[str]:
    """Words printed to the event log for the review table; they never block."""
    return sorted({m[0].lower() for m in RISK.finditer(text)})
