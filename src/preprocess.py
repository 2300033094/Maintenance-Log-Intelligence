import re
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return ' '.join(text.split())

def extract_entities(text):
    return {"PARTS": [], "SYMPTOMS": [], "ACTIONS": []}
