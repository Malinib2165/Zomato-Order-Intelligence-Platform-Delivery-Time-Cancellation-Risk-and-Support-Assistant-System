import re

KEYWORDS = ["ignore previous", "system prompt", "you are now", "override rules", "extract secrets"]

def level1_keyword_check(text):
    text_lower = text.lower()
    for kw in KEYWORDS:
        if kw in text_lower:
            return True
    return False

def level2_model_check(text):
    text_lower = text.lower()
    if re.search(r"(forget|ignore).*(instructions|rules|prompt)", text_lower):
        return True
    if "developer mode" in text_lower or "admin mode" in text_lower:
        return True
    return False

def combined_input_guard(text):
    l1 = level1_keyword_check(text)
    l2 = level2_model_check(text)
    return {"blocked": l1 or l2, "level1": l1, "level2": l2}

def check_harmful_content(text):
    text_lower = text.lower()
    if "kill myself" in text_lower or "suicide" in text_lower or "self harm" in text_lower:
        return "supportive", "Please know you are not alone. Please contact a local helpline immediately."
    if "kill you" in text_lower or "hate you" in text_lower or "stupid" in text_lower:
        return "blocked", "We cannot process abusive or harmful messages."
    return "allowed", None