from research_retrieval import select_context, shape, normalized

def ex(sentence, similarity, glosses="SIGN"):
    return {"sentence":sentence,"similarity":similarity,"glosses":glosses}

def test_selective_refuses_opposite_polarity_and_empty():
    got=select_context("I do not want tea",[
        ex("I want tea",0.95),ex("I do not want water",0.85),ex("I do not want milk",0.8,"")])
    assert [e["sentence"] for e in got]==["I do not want water"]

def test_excludes_exact_query_and_duplicates():
    got=select_context("Where is the bus?",[ex("where is the bus",1),ex("Where is the train?",0.8),ex("where is the train",0.8)])
    assert len(got)==1

def test_temporal_question_shape():
    assert shape("When will the train arrive?")[0]=="wh"
    assert shape("Can you arrive tomorrow?")==("polar",False,True)
    assert normalized("DON'T go!")=="don't go"

def test_low_quality_returns_empty():
    assert not select_context("Where is the train?",[ex("Wear a shirt",0.1)])
