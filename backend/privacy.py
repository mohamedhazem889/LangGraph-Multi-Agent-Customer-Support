"""Conservative demo guard: block entire text when a secret is suspected."""
import re

BLOCKED = '[Sensitive information removed. Do not share passwords or payment credentials.]'
_PATTERNS = [
    r'\b(?:password|passcode|passwd|pwd|cvv|cvc|pin|otp|api[ _-]?key|secret[ _-]?key|access[ _-]?token|database credentials|credit card|debit card|card number)\b',
    r'كلمة\s*(?:المرور|سر)|باسورد|رقم\s*(?:البطاقة|الكارت)|رمز\s*التحقق',
    r'(?<!\d)(?:\d[ -]?){13,19}(?!\d)',
    r'\b(?:gsk_|sk-|ghp_|github_pat_)[A-Za-z0-9_-]+',
    r'\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?):\/\/[^\s]+',
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----',
]
_PATTERN = re.compile('|'.join(_PATTERNS), re.IGNORECASE)

def sanitize(text: str) -> str:
    if text == BLOCKED:
        return text
    return BLOCKED if _PATTERN.search(text) else text

def sensitive(text: str) -> bool:
    return sanitize(text) == BLOCKED

def clean_data(value):
    if isinstance(value, str):
        return sanitize(value)
    if isinstance(value, list):
        return [clean_data(v) for v in value]
    if isinstance(value, dict):
        return {k: clean_data(v) for k, v in value.items()}
    return value
