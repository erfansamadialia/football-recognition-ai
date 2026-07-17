from __future__ import annotations

_STRINGS = {
    "player_recognized": {
        "en": "Player recognized",
        "fa": "بازیکن شناسایی شد",
    },
    "player_unknown": {
        "en": "No confident match found for this image",
        "fa": "هیچ تطابق مطمئنی برای این تصویر یافت نشد",
    },
    "no_answer_found": {
        "en": "I couldn't find information about that in the knowledge base.",
        "fa": "اطلاعاتی درباره‌ی این موضوع در پایگاه دانش پیدا نکردم.",
    },
    "invalid_image": {
        "en": "The uploaded file is not a valid image.",
        "fa": "فایل بارگذاری‌شده یک تصویر معتبر نیست.",
    },
    "service_unavailable": {
        "en": "The recognition model is not loaded yet. Please try again shortly.",
        "fa": "مدل شناسایی هنوز بارگذاری نشده است. لطفاً کمی بعد دوباره امتحان کنید.",
    },
}

def t(key: str, lang: str = "en") -> str:
    entry = _STRINGS.get(key)
    if not entry:
        return key
    return entry.get(lang, entry.get("en", key))

def detect_language(text: str) -> str:
    for ch in text:
        if "\u0600" <= ch <= "\u06FF":
            return "fa"
    return "en"
