from pathlib import Path
import csv,sys,pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eval"))
from run_reviewed_external import load_reviewed

def test_rejects_pending_references(tmp_path):
    p=tmp_path/"review.csv"
    p.write_text("id,english_input,reference_gloss_1,review_status\n1,Where are the books?,,pending\n")
    with pytest.raises(ValueError,match="review/label missing"):
        load_reviewed(p,1)

def test_rejects_duplicate_reviewed_inputs(tmp_path):
    p=tmp_path/"review.csv"
    p.write_text("id,english_input,reference_gloss_1,review_status\n1,Where are the books?,BOOK WHERE,approved\n2,where are the books,BOOK WHERE,approved\n")
    with pytest.raises(ValueError,match="Duplicate"):
        load_reviewed(p,1)

def test_accepts_independently_approved_file(tmp_path):
    p=tmp_path/"review.csv"
    p.write_text("id,english_input,reference_gloss_1,review_status\n1,Where are the books?,BOOK WHERE,approved\n")
    assert len(load_reviewed(p,1))==1
