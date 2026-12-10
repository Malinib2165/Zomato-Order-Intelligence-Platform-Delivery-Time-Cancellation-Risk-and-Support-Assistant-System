import re

ALLOW_LIST = ["zomato.com", "example.com"]

def mask_pii(text):
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", "[EMAIL_MASKED]", text)
    text = re.sub(r"\b\d{10}\b", "[PHONE_MASKED]", text)
    text = re.sub(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b", "[CARD_MASKED]", text)
    return text

def remove_links(text):
    def replacer(match):
        url = match.group(0)
        if any(domain in url for domain in ALLOW_LIST):
            return url
        return "[LINK_REMOVED]"
    return re.sub(r"https?://[^\s]+", replacer, text)

def output_guard(text):
    text = mask_pii(text)
    text = remove_links(text)
    return text