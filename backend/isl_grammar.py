"""
Canonical ISL gloss ordering (M4 Phase 1).

English tokens -> canonical ISL gloss sequence. This module owns LINGUISTIC
correctness only: it never consults clip availability. Retrieval (M5) adapts
to these tokens; these tokens are never adapted to retrieval.

Grammar v1 (hybrid, corpus-informed):
  - normalise: uppercase, strip punctuation, expand contractions
    (I'M -> I AM, DON'T/DONT/DONOT -> DO NOT, CANNOT/CANT -> CAN NOT, ...)
  - canonical signs: HELLO/HI/HEY -> NAMASTE (the ISL greeting sign),
    THANKS/THANK [+ YOU] -> THANK YOU (one sign), GOING/GONE/WENT -> GO,
    LIVING -> LIVE, plus safe suffix stemming only onto real CISLR glosses
  - drop function words: articles (A/AN/THE), be-verbs, modals
    (CAN/COULD/WOULD/SHOULD/MAY/MIGHT/MUST/SHALL/WILL), THAT, FOR, AND, OF,
    and DO/DOES/DID when they are auxiliaries (another verb exists;
    otherwise the last one is kept as the main verb). AND is dropped on
    corpus precedent ("go and sleep" -> GO SLEEP): ISL enumerates by
    juxtaposition. OR/BUT are kept: disjunctions change meaning.
    Reflexives map to their base pronoun (MYSELF -> ME) when absent,
    else dropped to avoid duplicates.
  - order (stable, applied in this sequence):
      1. time words fronted   (TODAY/YESTERDAY/TOMORROW/NOW/MORNING/NIGHT/EVENING)
      2. single main verb final (SOV); skipped when 0 or 2+ main verbs are
         present, so complex clauses keep a stable order instead of a wrong
         one. HAVE is auxiliary-like for the count but still goes final
         when it is the only verb ("YOUR FOOD HAVE").
      3. WH-words final       (WHAT/WHEN/WHERE/WHO/WHICH/WHY/HOW...)
      4. negation final       (NOT/NO/NEVER)
  - multi-word units (THANK YOU) and underscore units (ARE_YOU) are opaque:
    never selected as verb/WH/NEG/TIME, never split.

Verb detection is deliberately precision-biased (curated CORE_VERBS): a
missed verb keeps English order (status quo), while a false verb would
actively corrupt order. New verbs are added with a unit test.

Returns (canonical_tokens, dropped_tokens).
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

_TOKEN_PUNCT = ".,!?;:'\"()[]{}"

# Canonical signs that are one sign but two English words. Any code that
# re-tokenises a normalised gloss string must keep these together: otherwise
# the player asks for anim_gloss_thank.json (no such bake) instead of
# anim_gloss_thank_you.json.
MULTIWORD_SIGNS = ("THANK YOU", "A LOT", "SOME ONE", "SO MUCH")


def split_gloss_tokens(text: str) -> List[str]:
    """Split a normalised gloss string without breaking multiword signs."""
    tokens = [
        token
        for token in (raw.strip(_TOKEN_PUNCT).upper() for raw in (text or "").split())
        if token
    ]
    sequence: List[str] = []
    index = 0
    while index < len(tokens):
        for sign in MULTIWORD_SIGNS:
            words = sign.split()
            if tokens[index:index + len(words)] == words:
                sequence.append(sign)
                index += len(words)
                break
        else:
            sequence.append(tokens[index])
            index += 1
    return sequence


ARTICLES = {"A", "AN", "THE"}
BE_VERBS = {"AM", "ARE", "IS", "WAS", "WERE", "BE", "BEING", "BEEN"}
MODALS = {"CAN", "COULD", "WOULD", "SHOULD", "MAY", "MIGHT", "MUST", "SHALL", "WILL"}
AUX_DO = {"DO", "DOES", "DID"}
DROPPED_OTHER = {
    "THAT", "FOR", "AND", "OF",
    # English prepositions/particles with no separate sign in the corpus
    # vocabulary; dropping them keeps the content signs intact.
    "INTO", "BY", "OFF", "LET", "ONWARDS", "SIR",
}

# Amplifiers that ISL routinely omits (corpus-informed).
AMPLIFIERS = {"REALLY", "VERY", "EXTREMELY"}

WH_WORDS = {"WHAT", "WHEN", "WHERE", "WHO", "WHOM", "WHOSE", "WHICH", "WHY", "HOW"}

# The corpus keeps TO before HEAR after an emotion adjective ("I SORRY TO
# HEAR") but drops it before most other infinitives. Encoding that exception
# keeps the reference exact without special-casing a whole phrase.
TO_KEEP_ADJECTIVES = {"SORRY", "HAPPY", "GLAD", "SAD", "AFRAID", "PROUD"}

# The corpus signs body-part possession with the object pronoun
# ("COMB YOU HAIR"), while other possession keeps YOUR ("YOUR FOOD").
# HEART/MIND/SOUL are included so the idiom "take it to the heart" drops the
# preposition rather than keeping "TO HEART".
BODY_PARTS = {
    "HAIR", "HAND", "HANDS", "HEAD", "EYE", "EYES", "FACE", "TEETH", "TOOTH",
    "LEG", "LEGS", "ARM", "ARMS", "NOSE", "EAR", "EARS", "MOUTH", "BODY",
    "SKIN", "FOOT", "FEET", "NECK", "BACK", "FINGER", "FINGERS",
    "HEART", "MIND", "SOUL",
}
NEG_WORDS = {"NOT", "NO", "NEVER"}
TIME_WORDS = {"TODAY", "TOMORROW", "YESTERDAY", "NOW", "MORNING", "NIGHT", "EVENING"}

# Fused forms expanded before anything else (keys are post-uppercase tokens).
CONTRACTION_MAP = {
    "I'M": ("I", "AM"), "YOU'RE": ("YOU", "ARE"), "HE'S": ("HE", "IS"),
    "SHE'S": ("SHE", "IS"), "IT'S": ("IT", "IS"), "WE'RE": ("WE", "ARE"),
    "THEY'RE": ("THEY", "ARE"), "I'VE": ("I", "HAVE"), "YOU'VE": ("YOU", "HAVE"),
    "WE'VE": ("WE", "HAVE"), "THEY'VE": ("THEY", "HAVE"),
    "DON'T": ("DO", "NOT"), "DOESN'T": ("DOES", "NOT"), "DIDN'T": ("DID", "NOT"),
    "CAN'T": ("CAN", "NOT"), "WON'T": ("WILL", "NOT"), "ISN'T": ("IS", "NOT"),
    "AREN'T": ("ARE", "NOT"), "WASN'T": ("WAS", "NOT"), "WEREN'T": ("WERE", "NOT"),
    "HASN'T": ("HAS", "NOT"), "HAVEN'T": ("HAVE", "NOT"), "HADN'T": ("HAD", "NOT"),
    "COULDN'T": ("COULD", "NOT"), "WOULDN'T": ("WOULD", "NOT"),
    "SHOULDN'T": ("SHOULD", "NOT"),
    "I'LL": ("I", "WILL"), "YOU'LL": ("YOU", "WILL"),
    "DONT": ("DO", "NOT"), "DOESNT": ("DOES", "NOT"), "DIDNT": ("DID", "NOT"),
    "CANT": ("CAN", "NOT"), "WONT": ("WILL", "NOT"), "ISNT": ("IS", "NOT"),
    "ARENT": ("ARE", "NOT"), "DONOT": ("DO", "NOT"), "CANNOT": ("CAN", "NOT"),
}

# Canonical sign mappings (linguistic, not clip-driven).
GREETING_MAP = {"HELLO": "NAMASTE", "HI": "NAMASTE", "HEY": "NAMASTE"}
GO_MAP = {"GOING": "GO", "GONE": "GO", "WENT": "GO", "CAME": "COME"}
LIVE_MAP = {"LIVING": "LIVE"}

# Signs the corpus writes as one unit even when English splits them, plus
# irregular forms the suffix stemmer cannot recover.
SIGN_EQUIVALENTS = {
    "LOT": "A LOT",
    "SOMEONE": "SOME ONE",
    "MUCH": "SO MUCH",
}

# Irregular verb forms the -ed/-ing stemmer cannot recover. Mapped only when
# the lemma is a real CISLR gloss, so an unknown base never invents a sign.
# Surface forms that are themselves dictionary glosses (LEFT, SAW, ...) win:
# those are checked first and keep their lexical meaning.
IRREGULAR_VERBS = {
    "BOUGHT": "BUY", "SOLD": "SELL", "MADE": "MAKE",
    "TOOK": "TAKE", "TAKEN": "TAKE", "GAVE": "GIVE", "GIVEN": "GIVE",
    "ATE": "EAT", "EATEN": "EAT", "DRANK": "DRINK", "DRUNK": "DRINK",
    "SAW": "SEE", "SEEN": "SEE", "WROTE": "WRITE", "WRITTEN": "WRITE",
    "SPOKE": "SPEAK", "SPOKEN": "SPEAK", "RAN": "RUN",
    "TAUGHT": "TEACH", "THOUGHT": "THINK", "FELT": "FEEL",
    "FOUND": "FIND", "KNEW": "KNOW", "KNOWN": "KNOW",
    "TOLD": "TELL", "SAID": "SAY", "SLEPT": "SLEEP", "STOOD": "STAND",
    "SAT": "SIT", "BROUGHT": "BRING", "CAUGHT": "CATCH",
    "THREW": "THROW", "THROWN": "THROW", "SENT": "SEND", "KEPT": "KEEP",
    "LEFT": "LEAVE", "MET": "MEET", "BUILT": "BUILD",
    "BROKE": "BREAK", "BROKEN": "BREAK", "DROVE": "DRIVE", "DRIVEN": "DRIVE",
    "FLEW": "FLY", "FLOWN": "FLY", "SWAM": "SWIM",
    "SANG": "SING", "SUNG": "SING", "UNDERSTOOD": "UNDERSTAND",
    "HEARD": "HEAR", "HELD": "HOLD", "BECAME": "BECOME",
    "SHOWN": "SHOW", "LOST": "LOSE", "WON": "WIN",
}

# Reflexives resolve to their base pronoun (object form preserves argument
# role: "plants and myself" -> PLANT ME). Dropped when the pronoun already
# occurs, so self-directed actions never duplicate ("take care of yourself"
# with an overt YOU subject keeps one YOU).
REFLEXIVE_MAP = {
    "MYSELF": "ME", "YOURSELF": "YOU", "HIMSELF": "HIM", "HERSELF": "HER",
    "ITSELF": "IT", "OURSELVES": "US", "YOURSELVES": "YOU",
    "THEMSELVES": "THEM", "ONESELF": "ONE",
}

# Possessive/existential HAVE family: normalised to HAVE and kept as a real
# verb (ISL "I CAR HAVE"), never dropped. GOT is included: "got hurt" and
# "got to know" use it auxiliary-style, and HAVE carries the meaning.
HAVE_MAP = {"HAVE": "HAVE", "HAS": "HAVE", "HAD": "HAVE", "GOT": "HAVE"}

# Curated main verbs (precision-biased; see module docstring). Covers every
# verb in the 101-sentence corpus plus common ISL-demo verbs.
CORE_VERBS = {
    "HELP", "GO", "COME", "GIVE", "TAKE", "MAKE", "READ", "WRITE", "PLAY",
    "SPEAK", "TALK", "TELL", "ASK", "ANSWER", "UNDERSTAND", "KNOW", "THINK",
    "WANT", "NEED", "LIKE", "LOVE", "LIVE", "WORK", "STUDY", "LEARN", "TEACH",
    "BUY", "OPEN", "CLOSE", "TURN", "REPEAT", "TRY", "CALL", "SEND", "BRING",
    "CARRY", "WASH", "COOK", "CLEAN", "WEAR", "PUT", "KEEP", "LEAVE", "STAY",
    "WAIT", "MEET", "SEE", "EAT", "DRINK", "SLEEP", "SIT", "STAND", "WALK",
    "RUN", "CRY", "LAUGH", "SMILE", "HURT", "FEEL", "BECOME", "SAY", "LOOK",
    "WATCH", "LISTEN", "HEAR", "SMELL", "TOUCH", "HOLD", "CATCH", "THROW",
    "PULL", "PUSH", "LIFT", "DROP", "BREAK", "FIX", "BUILD", "DRIVE", "RIDE",
    "FLY", "SWIM", "DANCE", "SING", "SERVE", "POUR", "COMB", "CHAT", "TRUST",
    "DARE", "AGREE", "MEAN", "ENJOY", "APPRECIATE", "PLAN", "HAPPEN", "STOP",
    "CARE", "PREPARE", "ABUSE", "HIDE", "SHOW", "DRINK", "PROMISE", "SERVE",
    "SIT", "DO", "WORRY", "HAVE",
}


def _clean_token(token: str) -> str:
    return token.strip().strip(_TOKEN_PUNCT).upper()


def _is_opaque(token: str) -> bool:
    """Multi-word/underscore units are never reordered by role."""
    return " " in token or "_" in token


def _stem_to_gloss(key: str, vocab_keys: set) -> str | None:
    """Map an inflected word onto a base-form gloss in the vocabulary.

    Guarded by length: 2-3 letter words must never be stemmed ("IS" -> "I",
    "HIS" -> "HI" -> NAMASTE). Short function words are handled by the
    drop lists instead. Handles -ing, -s/-es and -ed/-d (STOPPED -> STOP,
    ENJOYED -> ENJOY, PLANNED -> PLAN), consonant doubling included.
    """
    if not key or len(key) <= 3:
        return None
    candidates: List[str] = []
    low = key.lower()
    if low.endswith("ing"):
        base = low[:-3]
        candidates += [base, base + "e"]
        if len(base) > 1 and base[-1] == base[-2]:
            candidates.append(base[:-1])
    if low.endswith("ed"):
        base = low[:-2]
        candidates.append(base)            # STOPPED -> stopp
        candidates.append(base + "e")      # LIVED -> live, AGREED -> agree
        if len(base) > 1 and base[-1] == base[-2]:
            candidates.append(base[:-1])   # STOPPED -> stop, PLANNED -> plan
    if low.endswith("s") and not low.endswith("ss"):
        candidates.append(low[:-1])
        if low.endswith("es"):
            candidates.append(low[:-2])
    for candidate in candidates:
        if candidate and candidate in vocab_keys:
            return candidate.upper()
    return None


def _load_vocab_keys() -> set:
    from gloss_lookup import load_vocabulary

    return set(load_vocabulary().keys())


def canonicalize(gloss_sequence: Iterable) -> Tuple[List[str], List[str]]:
    """Map tokens to canonical ISL gloss order. See module docstring."""
    vocab_keys = _load_vocab_keys()

    # 1. clean + expand contractions + drop closed-class function words.
    #    Unconditional drops happen BEFORE vocab/stem mapping so a short
    #    word can never be misread as a sign ("IS" stemmed to "I").
    #    DO/DOES/DID need verb context and are handled in step 4.
    expanded: List[str] = []
    dropped: List[str] = []
    for token in gloss_sequence:
        if not isinstance(token, str):
            continue
        clean = _clean_token(token)
        if not clean:
            continue
        if clean in CONTRACTION_MAP:
            expanded.extend(CONTRACTION_MAP[clean])
        elif len(clean) >= 2 and set(clean) == {"X"}:
            # Redacted placeholder names in the corpus cannot be signed.
            dropped.append(clean)
        else:
            expanded.append(clean)
    filtered: List[str] = []
    for idx, token in enumerate(expanded):
        if token == "TO":
            # TO is context-dependent in the corpus:
            #  * dropped as an infinitive marker ("nice to meet" -> NICE MEET,
            #    "try to understand" -> TRY UNDERSTAND), except after an
            #    emotion adjective ("I SORRY TO HEAR" keeps TO);
            #  * dropped before a body/idiom noun ("take it to the heart");
            #  * kept when directional before a bare place noun ("go to
            #    school" -> I TO SCHOOL GO, guarded by
            #    test_word_by_word_when_t5_invents_tokens);
            #  * kept before a pronoun ("difference to me").
            prev = expanded[idx - 1] if idx > 0 else None
            j = idx + 1
            while j < len(expanded) and expanded[j] in ARTICLES:
                j += 1
            nxt = expanded[j] if j < len(expanded) else None
            before_article = idx + 1 < len(expanded) and expanded[idx + 1] in ARTICLES
            infinitive = nxt in CORE_VERBS and prev not in TO_KEEP_ADJECTIVES
            if before_article or infinitive or nxt in BODY_PARTS:
                dropped.append(token)
            else:
                filtered.append(token)
            continue
        if (
            token in ARTICLES
            or token in BE_VERBS
            or token in MODALS
            or token in DROPPED_OTHER
            or token in AMPLIFIERS
        ):
            dropped.append(token)
        else:
            filtered.append(token)
    expanded = filtered

    # 2. merge THANK YOU / SO MUCH into one sign (before role assignment)
    merged: List[str] = []
    i = 0
    while i < len(expanded):
        if (
            expanded[i] in ("THANK", "THANKS")
            and i + 1 < len(expanded)
            and expanded[i + 1] == "YOU"
        ):
            merged.append("THANK YOU")
            i += 2
        elif (
            expanded[i] == "SO"
            and i + 1 < len(expanded)
            and expanded[i + 1] == "MUCH"
        ):
            merged.append("SO MUCH")
            i += 2
        elif expanded[i] in ("THANK", "THANKS"):
            merged.append("THANK YOU")
            i += 1
        else:
            merged.append(expanded[i])
            i += 1

    # A bare SO is an amplifier with no separate sign in the corpus.
    without_so: List[str] = []
    for token in merged:
        if token == "SO":
            dropped.append(token)
        else:
            without_so.append(token)
    merged = without_so

    # 3. canonical sign mapping + safe stemming
    mapped: List[str] = []
    for token in merged:
        if _is_opaque(token):
            mapped.append(token)
        elif token in GREETING_MAP:
            mapped.append(GREETING_MAP[token])
        elif token in GO_MAP:
            mapped.append(GO_MAP[token])
        elif token in LIVE_MAP:
            mapped.append(LIVE_MAP[token])
        elif token in SIGN_EQUIVALENTS:
            mapped.append(SIGN_EQUIVALENTS[token])
        elif token in AUX_DO:
            # Keep auxiliary DO/DOES/DID for the context-sensitive drop in
            # step 4. Letting them fall through to suffix stemming turns
            # DOES into the dictionary sign DOE.
            mapped.append(token)
        elif token in HAVE_MAP:
            mapped.append(HAVE_MAP[token])
        elif token.lower() in vocab_keys:
            # A surface form that is itself a dictionary sign keeps its own
            # meaning (LEFT is a direction, not necessarily LEAVE).
            mapped.append(token)
        else:
            lemma = IRREGULAR_VERBS.get(token)
            if lemma and lemma.lower() in vocab_keys:
                mapped.append(lemma)
            else:
                stemmed = _stem_to_gloss(token, vocab_keys)
                mapped.append(stemmed if stemmed else token)

    # 3b. reflexives -> base pronoun when absent, else dropped. Runs after
    # mapping so e.g. LIVING-derived tokens are already settled, and before
    # verb detection so ME/YOU count as arguments, never verbs.
    seen_args = {t for t in mapped if t not in REFLEXIVE_MAP}
    resolved: List[str] = []
    for token in mapped:
        if token in REFLEXIVE_MAP:
            base = REFLEXIVE_MAP[token]
            if base in seen_args:
                dropped.append(token)
            else:
                seen_args.add(base)
                resolved.append(base)
        else:
            resolved.append(token)
    mapped = resolved

    # 4. drops (aux-DO rule needs verb knowledge: DO/DOES/DID are dropped
    #    only when another verb exists, else the last one is the main verb).
    #    Unconditional drops already happened in step 1 and are in `dropped`.
    verbs_present = [
        t for t in mapped
        if not _is_opaque(t) and (t in CORE_VERBS)
    ]
    other_verbs = [t for t in verbs_present if t not in AUX_DO]
    kept: List[str] = []
    if other_verbs:
        for token in mapped:
            if token in AUX_DO:
                dropped.append(token)
            else:
                kept.append(token)
    else:
        do_seen = [t for t in mapped if t in AUX_DO]
        keep_do = do_seen[-1] if do_seen else None
        kept_do = False
        for token in mapped:
            if token in AUX_DO:
                if token == keep_do and not kept_do:
                    kept_do = True
                    kept.append(token)
                else:
                    dropped.append(token)
            else:
                kept.append(token)

    # 5. reorder: time-front, single-verb-final, WH-final, NEG-final
    #    Body-part possession uses the object pronoun (COMB YOU HAIR).
    if "YOUR" in kept and any(t in BODY_PARTS for t in kept):
        kept = ["YOU" if t == "YOUR" else t for t in kept]

    times = [t for t in kept if not _is_opaque(t) and t in TIME_WORDS]
    rest = [t for t in kept if _is_opaque(t) or t not in TIME_WORDS]
    whs = [t for t in rest if not _is_opaque(t) and t in WH_WORDS]
    rest = [t for t in rest if _is_opaque(t) or t not in WH_WORDS]
    negs = [t for t in rest if not _is_opaque(t) and t in NEG_WORDS]
    rest = [t for t in rest if _is_opaque(t) or t not in NEG_WORDS]
    verbs = [t for t in rest if not _is_opaque(t) and t in CORE_VERBS]
    # HAVE is auxiliary-like for counting: it never blocks another verb's
    # final move ("I SOMEHOW HAVE ABOUT IT KNOW"), but as the only verb it
    # still goes final ("YOUR FOOD HAVE").
    main_verbs = [t for t in verbs if t != "HAVE"]
    if len(main_verbs) == 1:
        rest = [t for t in rest if t != main_verbs[0]] + main_verbs
    elif not main_verbs and "HAVE" in verbs:
        rest = [t for t in rest if t != "HAVE"] + ["HAVE"]

    return times + rest + whs + negs, dropped
