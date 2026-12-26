"""Clause-aware word-by-word fallback regressions."""

import pytest

from fallback_gloss import fallback_gloss_sequence, split_clauses
from main import _normalise_gloss, stage_generate

TARGET = (
    "i am studying Artificial Intelligence, it is a branch of computer "
    "science, and very interesting i must add."
)
EXPECTED = [
    "I",
    "ARTIFICIAL",
    "INTELLIGENCE",
    "STUDY",
    "THAT",
    "COMPUTER",
    "SCIENCE",
    "BRANCH",
    "VERY",
    "INTERESTING",
]

# canonicalize() stems inflected words only onto real dictionary glosses.
VOCAB = {
    word: {}
    for word in (
        "happy", "study", "artificial", "branch", "computer", "science",
        "apple", "orange", "banana", "like", "fine", "thank", "you",
        "machine", "learn", "field", "friend", "read", "write", "speak",
        "walk", "sit", "talk", "buy", "cook", "bake", "grill",
    )
}


@pytest.fixture(autouse=True)
def _vocab(monkeypatch):
    import gloss_lookup

    monkeypatch.setattr(gloss_lookup, "load_vocabulary", lambda: VOCAB)


def test_target_sentence_clause_rules():
    assert split_clauses(TARGET) == [
        "i am studying Artificial Intelligence",
        "it is a branch of computer science",
        "and very interesting i must add",
    ]
    assert fallback_gloss_sequence(TARGET) == EXPECTED


@pytest.mark.parametrize("use_rag", [False, True])
def test_target_sentence_stage_generate_falls_back_to_expected_gloss(
    monkeypatch, use_rag
):
    import gloss_generator

    monkeypatch.setattr(gloss_generator, "is_model_available", lambda: True)
    monkeypatch.setattr(gloss_generator, "supports_context_prompt", lambda: True)
    monkeypatch.setattr(
        gloss_generator,
        "generate_gloss",
        lambda *a, **k: "I INTELLIGENCE INTERESTING INTERESTING",
    )

    out = stage_generate(TARGET, [], use_rag, allow_exact_match=False)

    assert out["method"] == "word_by_word"
    assert out["glosses"] == " ".join(EXPECTED)
    assert out["gloss_sequence"] == EXPECTED


def test_amplifier_kept_only_before_unrecorded_word():
    keep = _normalise_gloss(
        "I VERY INTERESTING", "i am very interesting",
        keep_fingerspelled_amplifiers=True,
    )
    assert keep == "I VERY INTERESTING"

    drop = _normalise_gloss(
        "I VERY HAPPY", "i am very happy",
        keep_fingerspelled_amplifiers=True,
    )
    assert drop == "I HAPPY"

    legacy = _normalise_gloss("I VERY INTERESTING", "i am very interesting")
    assert legacy == "I INTERESTING"


def test_fallback_clause_list_and_speaker_tag():
    assert split_clauses("i like apples, oranges and bananas") == [
        "i like apples oranges and bananas"
    ]
    assert fallback_gloss_sequence("i like apples, oranges and bananas") == [
        "I", "APPLE", "ORANGE", "BANANA", "LIKE",
    ]
    assert fallback_gloss_sequence("i am happy i must add") == ["I", "HAPPY"]
    assert fallback_gloss_sequence("it is a branch of computer science") == [
        "THAT", "COMPUTER", "SCIENCE", "BRANCH",
    ]


@pytest.mark.parametrize(
    "sentence",
    [
        TARGET,
        TARGET.upper(),
        "i am studying artificial intelligence, it's a branch of computer "
        "science, and very interesting i must add.",
        "i am studying artificial intelligence, it" + chr(0x2019) + "s a "
        "branch of computer science, and very interesting i must add.",
        "i am studying artificial intelligence it is a branch of computer "
        "science and very interesting i must add",
        "I am studying Artificial Intelligence. It is a branch of Computer "
        "Science. And very interesting I must add.",
        "i am studying artificial intelligence; it is a branch of computer "
        "science; and very interesting i should say!",
        "i am studying artificial intelligence, it is a branch of computer "
        "science, and very interesting, i must add.",
        "i am studying artificial intelligence, it is a branch of computer "
        "science, and very interesting i would like to add",
        "i am studying artificial intelligence, it is a branch of computer "
        "science, and very interesting i must tell you",
    ],
)
def test_target_clause_pattern_generalises_across_surface_variants(sentence):
    assert fallback_gloss_sequence(sentence) == EXPECTED
    raw = " ".join(fallback_gloss_sequence(sentence))
    assert _normalise_gloss(
        raw, sentence, keep_fingerspelled_amplifiers=True
    ) == " ".join(EXPECTED)


def test_target_pattern_with_time_word_and_other_presentational_head():
    assert fallback_gloss_sequence(
        "today i am studying artificial intelligence, it is a branch of "
        "computer science, and very interesting i must add."
    ) == ["TODAY", *EXPECTED]

    assert fallback_gloss_sequence(
        "i am studying machine learning, it is a part of computer science, "
        "and very exciting i must add."
    ) == [
        "I", "STUDY", "MACHINE", "LEARN", "THAT", "COMPUTER", "SCIENCE",
        "PART", "VERY", "EXCITING",
    ]


@pytest.mark.parametrize(
    "sentence,expected",
    [
        (
            "this is a field of computer science",
            ["THAT", "COMPUTER", "SCIENCE", "FIELD"],
        ),
        (
            "that is the story of two friends",
            ["THAT", "TWO", "FRIEND", "STORY"],
        ),
        (
            "it's a field of computer science",
            ["THAT", "COMPUTER", "SCIENCE", "FIELD"],
        ),
        (
            "that's a field of computer science",
            ["THAT", "COMPUTER", "SCIENCE", "FIELD"],
        ),
        # Not the article + "of" presentational shape.
        ("that is so kind of you", ["KIND", "YOU"]),
    ],
)
def test_presentational_rule_is_compositional(sentence, expected):
    assert fallback_gloss_sequence(sentence) == expected


@pytest.mark.parametrize(
    "sentence",
    [
        "i am happy i must add",
        "i am happy i should say",
        "i am happy we must mention",
        "i am happy i have to note",
        "i am happy i need to admit",
        "i am happy i would like to add",
        "i am happy i must tell you",
        "i am happy, i must add",
        "i am happy, and i must add",
        "i am happy. we should mention.",
    ],
)
def test_trailing_speaker_tags_are_general_filler(sentence):
    assert fallback_gloss_sequence(sentence) == ["I", "HAPPY"]


def test_speaker_tag_rule_does_not_drop_real_content():
    assert fallback_gloss_sequence("i must add") == ["I", "ADD"]
    assert fallback_gloss_sequence("i am happy i must add sugar") == [
        "I", "HAPPY", "I", "ADD", "SUGAR",
    ]


@pytest.mark.parametrize(
    "sentence,expected",
    [
        (
            "i like reading, writing and speaking",
            ["I", "LIKE", "READ", "WRITE", "SPEAK"],
        ),
        (
            "i bought cooked rice, baked beans and grilled fish",
            ["I", "BUY", "COOK", "RICE", "BAKE", "BEANS", "GRILL", "FISH"],
        ),
    ],
)
def test_comma_lists_and_participle_modifiers_stay_one_clause(
    sentence, expected
):
    assert len(split_clauses(sentence)) == 1
    assert fallback_gloss_sequence(sentence) == expected


def test_coordinated_clause_with_inflected_predicate_splits():
    sentence = "i like apples and oranges, and she likes bananas"
    assert split_clauses(sentence) == [
        "i like apples and oranges",
        "and she likes bananas",
    ]
    assert fallback_gloss_sequence(sentence) == [
        "I", "APPLE", "ORANGE", "LIKE", "SHE", "BANANA", "LIKE",
    ]


def test_adverb_order_is_clause_local_and_never_crosses_verbs():
    assert fallback_gloss_sequence("speak softly") == ["SOFTLY", "SPEAK"]
    assert _normalise_gloss("SOFTLY SPEAK", "speak softly") == "SPEAK SOFTLY"

    assert split_clauses("speak softly and walk quickly") == [
        "speak softly and walk quickly"
    ]
    assert _normalise_gloss(
        "SPEAK SOFTLY WALK QUICKLY", "speak softly and walk quickly"
    ) == "SPEAK SOFTLY WALK QUICKLY"

    assert split_clauses("speak softly, then sit quietly") == [
        "speak softly",
        "then sit quietly",
    ]
    assert _normalise_gloss(
        "SOFTLY SPEAK THEN QUIETLY SIT",
        "speak softly, then sit quietly",
    ) == "SPEAK SOFTLY THEN SIT QUIETLY"

    # A fronted comparative adverb follows its verb, matching the corrected ref.
    assert _normalise_gloss(
        "YOU PLEASE SLOWER TALK", "could you please talk slower"
    ) == "YOU PLEASE TALK SLOWER"


def test_clause_fallback_does_not_scramble_adjectives_as_adverbs():
    assert fallback_gloss_sequence("do not make me angry") == [
        "ME", "ANGRY", "MAKE", "NOT",
    ]
    assert _normalise_gloss("ME ANGRY MAKE NOT", "do not make me angry") == (
        "ME ANGRY MAKE NOT"
    )


def test_auxiliary_do_survives_clause_local_canonicalisation():
    assert fallback_gloss_sequence("you do anything, i do not care") == [
        "YOU", "ANYTHING", "DO", "I", "CARE", "NOT",
    ]
    assert fallback_gloss_sequence("it does not make any difference to me") == [
        "IT", "ANY", "DIFFERENCE", "TO", "ME", "MAKE", "NOT",
    ]


def test_clause_local_verb_order_for_two_clause_sentence():
    sentence = "you need a medicine, take this one"
    assert split_clauses(sentence) == ["you need a medicine", "take this one"]
    sequence = fallback_gloss_sequence(sentence)
    assert sequence == ["YOU", "MEDICINE", "NEED", "THIS", "ONE", "TAKE"]


def test_fallback_keeps_amplifier_before_fingerspelled_adjective():
    sentence = (
        "i am studying artificial intelligence, it is a branch of computer "
        "science, and really exciting we must note."
    )
    expected = [
        "I", "ARTIFICIAL", "INTELLIGENCE", "STUDY", "THAT", "COMPUTER",
        "SCIENCE", "BRANCH", "REALLY", "EXCITING",
    ]
    raw = " ".join(fallback_gloss_sequence(sentence))
    assert _normalise_gloss(
        raw, sentence, keep_fingerspelled_amplifiers=True
    ) == " ".join(expected)
