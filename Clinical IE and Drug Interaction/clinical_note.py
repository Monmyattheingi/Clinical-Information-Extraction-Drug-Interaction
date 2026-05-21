import streamlit as st
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import pandas as pd
import re
import itertools


MODEL_NAME = "nlpie/clinical-distilbert-i2b2-2010"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)

ner_pipeline = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy=None
)


drug_df = pd.read_csv("drug_interactions_50.csv")


drug_list = set(
    drug_df["drug1"].str.lower().str.strip()
).union(
    drug_df["drug2"].str.lower().str.strip()
)



def merge_entities(raw_entities):
    merged = []
    current = None

    for e in raw_entities:
        word = e["word"]
        label = e["entity"]
        clean_label = label.split("-")[-1]

        if current is None:
            current = {"word": word, "label": clean_label}
        else:
            if clean_label == current["label"]:
                if word.startswith("##"):
                    current["word"] += word[2:]
                else:
                    current["word"] += " " + word
            else:
                merged.append(current)
                current = {"word": word, "label": clean_label}

    if current:
        merged.append(current)

    return merged


def map_label(label, text):
    label = label.lower()
    text_lower = text.lower()

    if label == "problem":
        if any(w in text_lower for w in ["pain","fever","cough","headache","nausea"]):
            return "Symptom"
        else:
            return "Disease"

    if label == "test":
        return "Test"

    return None 


neg_words = ["no", "denies", "without", "not"]

def detect_negation(text, entity):
    text_lower = text.lower()
    for neg in neg_words:
        pattern = neg + r".{0,30}" + re.escape(entity.lower())
        if re.search(pattern, text_lower):
            return True
    return False


def extract_medications(note):
    meds = set()
    note_lower = note.lower()

    for drug in drug_list:
        pattern = r"\b" + re.escape(drug) + r"\b"
        if re.search(pattern, note_lower):
            meds.add(drug.capitalize())

    return list(meds)

def check_interactions_local(drug_list_input):
    interactions = []
    meds_lower = [d.lower() for d in drug_list_input]

    for pair in itertools.combinations(meds_lower, 2):
        d1, d2 = pair

        match = drug_df[
            ((drug_df["drug1"].str.lower() == d1) & (drug_df["drug2"].str.lower() == d2)) |
            ((drug_df["drug1"].str.lower() == d2) & (drug_df["drug2"].str.lower() == d1))
        ]

        for _, row in match.iterrows():
            interactions.append({
                "Drug1": row["drug1"],
                "Drug2": row["drug2"],
                "Severity": row["severity"],
                "Side Effects": row["side_effects"],
                "Recommendation": row["recommendation"]
            })

    return interactions


def process_clinical_notes(notes_list, extra_meds=None):

    all_entities = []
    all_relations = []
    all_drugs = []

    for note in notes_list:

        raw = ner_pipeline(note)
        merged = merge_entities(raw)

        entities = []

        for e in merged:
            mapped_label = map_label(e["label"], e["word"])
            if mapped_label:
                entities.append({
                    "Entity": e["word"],
                    "Label": mapped_label,
                    "Negated": detect_negation(note, e["word"])
                })

        meds = extract_medications(note)

        for med in meds:
            entities.append({
                "Entity": med,
                "Label": "Medication",
                "Negated": False
            })

        doses = []
        for match in re.finditer(r"\b\d+\s*(mg|ml|g)\b", note.lower()):
            dose = match.group()
            doses.append(dose)
            entities.append({
                "Entity": dose,
                "Label": "Dosage",
                "Negated": False
            })

        durations = []
        for match in re.finditer(r"\b\d+\s*(day|days|week|weeks|month|months)\b", note.lower()):
            duration = match.group()
            durations.append(duration)
            entities.append({
                "Entity": duration,
                "Label": "Duration",
                "Negated": False
            })

        relations = []

        for dose in doses:
            dose_pos = note.lower().find(dose)

            closest_med = None
            min_distance = 9999

            for med in meds:
                med_pos = note.lower().find(med.lower())
                if med_pos != -1:
                    distance = abs(dose_pos - med_pos)
                    if distance < min_distance:
                        min_distance = distance
                        closest_med = med

            if closest_med:
                relations.append({
                    "Relation": "Medication → Dosage",
                    "From": closest_med,
                    "To": dose
                })

        all_entities += entities
        all_relations += relations
        all_drugs += meds

    if extra_meds:
        cleaned_extra = [m.strip().capitalize() for m in extra_meds]
        for m in cleaned_extra:
            all_entities.append({
                "Entity": m,
                "Label": "Medication",
                "Negated": False
            })
        all_drugs += cleaned_extra

    interactions = check_interactions_local(all_drugs)

    return all_entities, all_relations, interactions



st.set_page_config(page_title="💊 Clinical IE & Drug Interaction", layout="wide")

st.markdown("<h1 style='text-align:center;color:#4B8BBE;'>💊 Clinical IE & Drug Interactions</h1>", unsafe_allow_html=True)
st.markdown("---")

if "history" not in st.session_state:
    st.session_state.history = []

if "selected_case" not in st.session_state:
    st.session_state.selected_case = None

st.sidebar.header("📝 History")

for idx, case in enumerate(st.session_state.history):
    if st.sidebar.button(f"Case {idx+1}", key=f"case_{idx}"):
        st.session_state.selected_case = idx

with st.form("analyze_form", clear_on_submit=True):

    st.markdown("### 🖊️ Enter Clinical Note(s)")
    note_input = st.text_area("", height=150)
    extra_input = st.text_input("Extra Medications (comma separated)")

    submitted = st.form_submit_button("Analyze", use_container_width=True)

    if submitted:
        notes_list = [n.strip() for n in note_input.split("\n") if n.strip()]
        extra_meds = [m.strip() for m in extra_input.split(",") if m.strip()]

        entities, relations, interactions = process_clinical_notes(notes_list, extra_meds)

        st.session_state.history.append({
            "notes": notes_list,
            "extra_meds": extra_meds,
            "entities": entities,
            "relations": relations,
            "interactions": interactions
        })

        st.session_state.selected_case = len(st.session_state.history) - 1


if st.session_state.selected_case is not None:

    case = st.session_state.history[st.session_state.selected_case]

    st.markdown("### 📄 Clinical Note(s)")
    st.code("\n".join(case["notes"]))

    if case["extra_meds"]:
        st.markdown("### 💊 Extra Medications")
        st.info(", ".join(case["extra_meds"]))

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🏷️ Extracted Entities")
        st.dataframe(pd.DataFrame(case["entities"]), use_container_width=True)

    with col2:
        st.markdown("### 🔗 Relationships")
        st.dataframe(pd.DataFrame(case["relations"]), use_container_width=True)

    st.markdown("### ⚠️ Drug Interactions")

    if case["interactions"]:
        st.dataframe(pd.DataFrame(case["interactions"]), use_container_width=True)
    else:
        st.success("No interactions found.")