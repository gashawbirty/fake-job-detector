
features.py
100%
import re
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SHORT_LINK_PATTERN = re.compile(
    r"\b(?:bit\.ly|tinyurl\.com|t\.me|goo\.gl|ow\.ly|rb\.gy|cutt\.ly|is\.gd)\b",
    re.IGNORECASE,
)
EMAIL_FREE_PATTERN = re.compile(
    r"\b[\w.+-]+@(?:gmail|yahoo|hotmail|outlook|ymail|aol|mail)\.(?:com|net|org)\b",
    re.IGNORECASE,
)
TG_HANDLE_PATTERN = re.compile(r"(?:^|\s)@[A-Za-z0-9_]{4,}|t\.me/[A-Za-z0-9_]+", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)\d{3}[\s-]?\d{4}")
CURRENCY_HIGH_PATTERN = re.compile(
    r"(?:\$|€|£|etb|birr|usd)\s?\d{2,3}[,.]?\d{0,3}\s?(?:/\s?(?:day|wk|week|hr|hour|mo|month))?",
    re.IGNORECASE,
)
RUSH_WORDS = {
    "urgent", "urgently", "apply now", "immediate", "hiring now",
    "limited slots", "limited space", "no interview", "act fast", "hurry",
}
FEE_WORDS = {
    "registration fee", "training fee", "deposit", "processing fee",
    "pay", "fee", "western union", "telebirr", "cbe birr", "bank transfer",
}
SCAM_PHRASES = {
    "work from home", "easy money", "no experience needed", "earn daily",
    "guaranteed income", "dm me", "inbox me", "whatsapp",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_clue_dict(text: str, has_company_info: bool = True, has_logo: bool = True) -> Dict[str, float]:
    raw = text if isinstance(text, str) else ""
    lower = raw.lower()
    upper_chars = sum(1 for c in raw if c.isupper())
    alpha_chars = max(sum(1 for c in raw if c.isalpha()), 1)

    rush_hits = sum(1 for phrase in RUSH_WORDS if phrase in lower)
    fee_hits = sum(1 for phrase in FEE_WORDS if phrase in lower)
    scam_hits = sum(1 for phrase in SCAM_PHRASES if phrase in lower)
    urls = URL_PATTERN.findall(raw)
    mentions_company = any(k in lower for k in ("company", "ltd", "inc", "plc", "ngo", "organization", "ministry"))

    return {
        "missing_company_info": float((not has_company_info) or (not mentions_company)),
        "missing_logo": float(not has_logo),
        "free_email_flag": float(bool(EMAIL_FREE_PATTERN.search(raw))),
        "telegram_contact_flag": float(bool(TG_HANDLE_PATTERN.search(raw))),
        "phone_number_flag": float(bool(PHONE_PATTERN.search(raw))),
        "salary_mentioned_flag": float(bool(CURRENCY_HIGH_PATTERN.search(raw))),
        "rush_word_count": float(rush_hits),
        "fee_word_count": float(fee_hits),
        "scam_phrase_count": float(scam_hits),
        "uppercase_ratio": float(upper_chars / alpha_chars),
        "exclamation_count": float(raw.count("!")),
        "short_or_many_links": float(len(SHORT_LINK_PATTERN.findall(raw)) + (1 if len(urls) >= 2 else 0)),
    }


class SocialMediaClueExtractor(BaseEstimator, TransformerMixin):
    FEATURE_NAMES: List[str] = list(extract_clue_dict("").keys())

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            rows = []
            for _, row in X.iterrows():
                text = row.get("full_text", "")
                has_company = bool(str(row.get("company_profile", "")).strip())
                logo_val = row.get("has_company_logo", 1)
                has_logo = False if str(logo_val).strip() in {"0", "False", "false", "nan", ""} else True
                rows.append(list(extract_clue_dict(text, has_company, has_logo).values()))
            return np.asarray(rows, dtype=np.float64)
        return np.asarray([list(extract_clue_dict(t).values()) for t in X], dtype=np.float64)
Displaying features.py.
