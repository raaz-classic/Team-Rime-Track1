"""Test sentences. The three mandatory anchors are used verbatim. Everything else was written for this project.

Maithili sentences were written by the model and MUST be verified by a native Maithili speaker.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

MANDATORY = {
    "hi": "नमस्ते, आपका OTP 482910 है और आपके खाते में Rs 500 जमा हो गए हैं।",
    "ta": "வணக்கம், உங்கள் OTP 482910, உங்கள் account-இல் Rs 500 credit ஆகிவிட்டது.",
    "en": "Hello, your OTP is 482910 and Rs 500 has been credited to your account on 12/03/2026.",
}

# (id, lang, text, category)
SENTENCES = [
    # ---------------- Hindi ----------------
    ("hi_00", "hi", MANDATORY["hi"], "bank_otp_payment"),
    ("hi_01", "hi", "आपका ऑर्डर नंबर 77310 आज शाम 7 बजे तक पहुँच जाएगा।", "delivery_tracking"),
    ("hi_02", "hi", "कृपया अपना चार अंकों का PIN 4826 दोबारा दर्ज करें।", "pin_reference"),
    ("hi_03", "hi", "क्या आप कल सुबह 10:30 बजे बात कर सकते हैं?", "question"),
    ("hi_04", "hi", "आपकी डॉक्टर अपॉइंटमेंट 15/04/2026 को दोपहर 3:45 बजे पक्की हो गई है, कृपया पंद्रह मिनट पहले पहुँचें।",
     "appointment_booking"),
    ("hi_05", "hi", "हमें खेद है कि आपकी शिकायत अभी तक हल नहीं हुई, इसलिए मैं संदर्भ संख्या 58213 अपने वरिष्ठ अधिकारी को भेज रहा हूँ।",
     "apology_escalation"),
    ("hi_06", "hi", "कच्चा पापड़, पक्का पापड़; खड़क सिंह के खड़कने से खड़कती हैं खिड़कियाँ, और ठठेरा ठक-ठक करता है।",
     "tongue_twister"),
    ("hi_07", "hi", "दिल्ली से जयपुर जाने वाली ट्रेन बारिश की वजह से 45 मिनट देरी से चल रही है, आज शाम बारिश की संभावना 80% है, "
     "अधिक जानकारी के लिए कृपया 9876543210 पर कॉल करें।", "weather_travel_phone"),
    ("hi_08", "hi", "वाह, यह सुनकर मुझे सच में बहुत खुशी हुई! आपका loan approve हो गया है और Rs 2,50,000 की राशि अगले दो working days "
     "में आपके account में transfer कर दी जाएगी।", "emotional_code_mixed"),
    # ---------------- English ----------------
    ("en_00", "en", MANDATORY["en"], "bank_otp_payment"),
    ("en_01", "en", "Your order 55190 will arrive by 6:30 PM today.", "delivery_tracking"),
    ("en_02", "en", "Would you like me to reschedule your call for tomorrow?", "question"),
    ("en_03", "en", "Please never share your PIN 7305 with anyone.", "pin_reference"),
    ("en_04", "en", "Your appointment with Doctor Mehta is confirmed for 21/05/2026 at 11:15 AM, please arrive ten minutes early.",
     "appointment_booking"),
    ("en_05", "en", "I am really sorry, but I cannot change the delivery address after dispatch; I will connect you to a senior "
     "executive right away.", "apology_refusal_escalation"),
    ("en_06", "en", "Six thick thistle sticks; the sixth sheikh's sixth sheep is sick, so she sells sea shells by the sea shore.",
     "tongue_twister"),
    ("en_07", "en", "Due to heavy rain, flight 2147 to Chennai is delayed by 40 minutes; first, check the app, second, collect "
     "your new boarding pass, and third, call 9123456780 if you need help.", "weather_travel_numbered_list_phone"),
    ("en_08", "en", "Congratulations, this is wonderful news! Your loan has been approved at an interest rate of 8.5% and "
     "Rs 1,25,000 will reach your account within two working days.", "emotional_percentage_amount"),
    # ---------------- Tamil ----------------
    ("ta_00", "ta", MANDATORY["ta"], "bank_otp_payment_code_mixed"),
    ("ta_01", "ta", "உங்கள் பார்சல் இன்று மாலை 6:30 மணிக்கு வந்துவிடும்.", "delivery_tracking"),
    ("ta_02", "ta", "தயவுசெய்து உங்கள் ரகசிய பின் எண் 3917, இதை யாருடனும் பகிர வேண்டாம்.", "pin_reference"),
    ("ta_03", "ta", "நாளை காலை 10 மணிக்கு உங்களுக்கு வசதியாக இருக்குமா?", "question"),
    ("ta_04", "ta", "உங்கள் மருத்துவர் சந்திப்பு 18/06/2026 அன்று மதியம் 2:15 மணிக்கு உறுதி செய்யப்பட்டுள்ளது, பதினைந்து நிமிடம் "
     "முன்னதாக வாருங்கள்.", "appointment_booking"),
    ("ta_05", "ta", "சிரமத்திற்கு மன்னிக்கவும், உங்கள் புகார் எண் 60427 இன்னும் தீர்க்கப்படவில்லை, அதனால் இதை எங்கள் மூத்த "
     "அதிகாரியிடம் அனுப்புகிறேன்.", "apology_escalation"),
    ("ta_06", "ta", "வாழைப்பழத் தோல் வழுக்கி ஏழைக் கிழவன் கீழே விழுந்தான், மழையில் நனைந்த சிறிய கோழி குளத்தில் "
     "குளித்துவிட்டுப் பறந்தது.", "tongue_twister_zh_lla_rra"),
    ("ta_07", "ta", "சென்னையிலிருந்து மதுரை செல்லும் ரயில் கனமழை காரணமாக 50 நிமிடங்கள் தாமதமாக வருகிறது, இன்று மாலை மழைக்கான "
     "வாய்ப்பு 70% உள்ளது, தயவுசெய்து உங்கள் பயணத்தை அதற்கேற்ப திட்டமிடுங்கள், மேலும் விவரங்களுக்கு 9445012345 என்ற "
     "எண்ணை அழைக்கவும்.", "weather_travel_phone"),
    ("ta_08", "ta", "அருமை, இது உண்மையிலேயே மகிழ்ச்சியான செய்தி! உங்கள் loan approve ஆகிவிட்டது, Rs 75,000 அடுத்த இரண்டு "
     "working days-க்குள் உங்கள் account-க்கு transfer செய்யப்படும், இந்த நல்ல செய்திக்கு எங்கள் குழுவின் சார்பில் "
     "மனமார்ந்த வாழ்த்துகள்!", "emotional_code_mixed"),
    # ---------------- Maithili (model-written, needs native-speaker verification) ----------------
    ("mai_00", "mai", "नमस्कार, अहाँक OTP 482910 अछि आ अहाँक खाता मे Rs 500 जमा भऽ गेल अछि।", "bank_otp_payment_entity"),
    ("mai_01", "mai", "अहाँक ऑर्डर संख्या 30418 आइ साँझ 7 बजे धरि पहुँचि जाएत।", "delivery_tracking"),
    ("mai_02", "mai", "कृपया अपन PIN 5062 ककरो संग नहि बाँटू।", "pin_reference"),
    ("mai_03", "mai", "की अहाँ काल्हि भोर 9 बजे बात कऽ सकैत छी?", "question"),
    ("mai_04", "mai", "अहाँक डॉक्टर सँ भेंट 22/07/2026 केँ दुपहर 4:30 बजे तय भऽ गेल अछि, कृपया पन्द्रह मिनट पहिने आबि जाउ।",
     "appointment_booking"),
    ("mai_05", "mai", "हमरा खेद अछि जे अहाँक शिकायत एखन धरि हल नहि भेल, तेँ हम एकरा अपन वरिष्ठ अधिकारी लग पठा रहल छी।",
     "apology_escalation"),
    ("mai_06", "mai", "ठठेरा ठाढ़ भऽ कऽ कच्चा-पक्का बर्तन ठकठकबैत छथि, आ घड़ी-घड़ी झाड़ू सँ खटिया झाड़ैत छथि।", "tongue_twister"),
    ("mai_07", "mai", "दरभंगा सँ पटना जाएवला गाड़ी बरखाक कारणेँ 35 मिनट देरी सँ चलि रहल अछि, आइ साँझ बरखाक संभावना 60% अछि, "
     "बेसी जानकारी लेल कृपया 9431012345 पर फोन करू।", "weather_travel_phone"),
    ("mai_08", "mai", "वाह, ई सुनि कऽ हमरा बड़ खुशी भेल! अहाँक loan approve भऽ गेल अछि आ Rs 1,50,000 अगिला दू working days मे "
     "अहाँक account मे transfer कऽ देल जाएत।", "emotional_code_mixed"),
]


def word_count(text: str) -> int:
    return len(text.split())


def length_bucket(n: int) -> str:
    return "short" if n <= 12 else ("medium" if n <= 25 else "long")


def entity_types(text: str) -> list[str]:
    t = []
    if re.search(r"\bOTP\b", text): t.append("otp")
    if re.search(r"(Rs\.?|₹)\s?[\d,]+", text): t.append("currency")
    if re.search(r"\b\d{1,2}/\d{1,2}/\d{4}\b", text): t.append("date")
    if re.search(r"\b\d{1,2}:\d{2}\b", text): t.append("time")
    if re.search(r"\d%", text): t.append("percentage")
    if re.search(r"\bPIN\b|பின் எண்", text): t.append("pin")
    if re.search(r"(?<![\d,])\d{10}(?![\d,])", text): t.append("phone")
    for m in re.finditer(r"(?<![\d,./:])\d{5}(?![\d,./:%])", text):
        t.append("id"); break
    if re.search(r"[A-Za-z]", text) and re.search(r"[ऀ-ॿ஀-௿]", text): t.append("code_mixed")
    return t


def build(out_path: Path | None = None) -> list[dict]:
    rows = []
    for sid, lang, text, cat in SENTENCES:
        n = word_count(text)
        rows.append({"id": sid, "language": lang, "text": text, "word_count": n, "length_bucket": length_bucket(n),
                     "category": cat, "entity_types": entity_types(text), "mandatory": text in MANDATORY.values(),
                     "needs_native_verification": lang == "mai"})
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    return rows


if __name__ == "__main__":
    rows = build(Path(__file__).parent / "outputs/reports/test_sentences.json")
    for r in rows:
        print(f'{r["id"]:7s} {r["word_count"]:3d} {r["length_bucket"]:6s} {r["category"]:36s} {r["entity_types"]}')
