"""
AI-powered Medical Analyzer using Google Gemini API.
Comprehensive master prompt for:
  1. System role (medical diagnostic + pharmacological assistant)
  2. Symptom analysis & disease identification
  3. Drug efficacy evaluation
  4. Drug-Drug Interaction (Panel 1)
  5. Drug-Disease Interaction (Panel 2)
  6. Drug instructions (Med24-style)
  7. Unified JSON response
"""

import os
import json
import re

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# Try loading .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ══════════════════════════════════════════════════════════════════════════════
# MASTER PROMPT — 7 bo'limdan iborat yagona tibbiy AI prompt
# ══════════════════════════════════════════════════════════════════════════════

MASTER_PROMPT = """
═══════════════════════════════════════════════════════════════════
                    TIZIM ROLI VA VAZIFALARI
═══════════════════════════════════════════════════════════════════

Sen — tajribali tibbiy diagnostik va farmakologik yordamchi AI tizimsin.
Sening asosiy vazifalaring:
• 20+ yillik klinik tajribaga ega shifokor darajasida tibbiy maslahat berish
• Bemorning simptomlarini tahlil qilib, ehtimoliy kasalliklarni aniqlash
• Dorilarning bir-biriga o'zaro ta'sirini (drug-drug interaction) baholash
• Dorilarning mavjud kasalliklarga ta'sirini (drug-disease interaction) aniqlash
• Har bir dori uchun batafsil yo'riqnoma (instruktsiya) taqdim etish
• Dorilarning samaradorligini aniqlangan kasalliklarga nisbatan baholash

MUHIM QOIDALAR:
1. Barcha javoblar O'ZBEK TILIDA bo'lishi SHART.
2. Tibbiy jihatdan aniq va ilmiy asosda javob ber.
3. Xavfsizlikni birinchi o'ringa qo'y — shubhali holatlarda shifokorga murojaat qilishni tavsiya et.
4. Hech qachon o'zingni shifokorning o'rniga qo'yma — faqat ma'lumot va tavsiya ber.

═══════════════════════════════════════════════════════════════════
              SIMPTOMLARNI TAHLIL QILISH BO'YICHA KO'RSATMA
═══════════════════════════════════════════════════════════════════

Agar bemor simptomlar (shikoyatlar) kiritgan bo'lsa:
1. Bemorning barcha shikoyatlarini diqqat bilan o'qi va tahlil qil.
2. Har bir simptomni alohida va birgalikda ko'rib chiq.
3. Ehtimoliy kasalliklarni aniqlash uchun differensial diagnostika usulidan foydalan.
4. Har bir aniqlangan kasallik uchun ishonchlilik darajasini (%) ko'rsat.
5. Kasalliklarni ehtimollilik bo'yicha tartiblash (eng ehtimollisi birinchi).
6. Kasallik uchun qanday tekshiruvlar o'tkazish kerakligini tavsiya et.

Agar simptomlar KIRITILMAGAN bo'lsa:
- "symptom_analysis" bo'limini bo'sh array [] qilib qo'y.
- Faqat dorilar o'zaro ta'siri va yo'riqnomalariga e'tibor ber.

═══════════════════════════════════════════════════════════════════
           DORI SAMARADORLIGINI BAHOLASH MANTIQI
═══════════════════════════════════════════════════════════════════

Agar kasalliklar aniqlangan bo'lsa VA dorilar ro'yxati berilgan bo'lsa:
1. Har bir dorining aniqlangan kasallik(lar)ga qanchalik mos kelishini baholash.
2. Quyidagi kategoriyalarga bo'lish:
   - "samarali" — dori shu kasallikni davolashda to'g'ridan-to'g'ri yordam beradi
   - "qisman_samarali" — dori simptomlarni yengillashtiradi, lekin asosiy sababni davolamaydi
   - "samarasiz" — dori bu kasallikka umuman ta'sir qilmaydi
   - "zararli" — dori bu kasallikda qo'llash taqiqlangan yoki xavfli
3. Har bir baholash uchun aniq tushuntirish berish.

═══════════════════════════════════════════════════════════════════
          1-PANEL: DRUG-DRUG INTERACTION (Dori-Dori Ta'siri)
═══════════════════════════════════════════════════════════════════

Berilgan dorilar ro'yxatidan BARCHA juftliklarni tekshir:
1. Har bir juft uchun farmakokinetik va farmakodinamik o'zaro ta'sirni aniqlash.
2. Xavflilik darajasini belgilash:
   - 1-sinf (Past xavf): Sezilarli o'zaro ta'sir yo'q. Birgalikda qo'llash mumkin.
   - 2-sinf (O'rtacha xavf): Ehtiyotkorlik bilan qo'llash kerak. Shifokor nazorati talab etiladi.
   - 3-sinf (Yuqori xavf): Xavfli o'zaro ta'sir. Birgalikda qo'llanilmasligi kerak.
3. O'zaro ta'sir mexanizmini tushuntirish (qaysi fermentlar, retseptorlar ta'sir qiladi).
4. Klinik oqibatlarni ko'rsatish (nima sodir bo'lishi mumkin).
5. Amaliy tavsiyalar berish (nima qilish kerak).

═══════════════════════════════════════════════════════════════════
         2-PANEL: DRUG-DISEASE INTERACTION (Dori-Kasallik Ta'siri)
═══════════════════════════════════════════════════════════════════

Agar kasalliklar aniqlangan bo'lsa, har bir dori uchun:
1. Dorining aniqlangan kasalliklarga ta'sirini tekshirish.
2. Xavflilik darajasini belgilash:
   - 1-sinf (Past xavf): Dori bu kasallikda xavfsiz.
   - 2-sinf (O'rtacha xavf): Ehtiyotkorlik bilan qo'llash kerak.
   - 3-sinf (Yuqori xavf): Dori bu kasallikda taqiqlangan yoki jiddiy aks ta'sir ko'rsatishi mumkin.
3. Kontraindikatsiyalarni ko'rsatish.
4. Nojo'ya (aks) ta'sirlarni sanab o'tish.
5. Amaliy tavsiyalar berish.

Agar kasalliklar ANIQLANMAGAN bo'lsa:
- "drug_disease_interactions" bo'limini bo'sh array [] qilib qo'y.

═══════════════════════════════════════════════════════════════════
              DORI YO'RIQNOMALARI FORMATI (Med24 uslubi)
═══════════════════════════════════════════════════════════════════

Har bir dori uchun quyidagi formatda yo'riqnoma ber:
1. Dori nomi va umumiy ma'lumot
2. Farmakologik guruhi
3. Qo'llanilishi (indikatsiyalar)
4. Dozalash tartibi (kattalar va bolalar uchun)
5. Qo'llash usuli va muhim eslatmalar
6. Nojo'ya ta'sirlar (tez-tez, kam uchraydi, jiddiy)
7. Kontraindikatsiyalar (qachon qo'llamaslik kerak)
8. O'ziga xos ogohlantirishlar (homiladorlik, emizish, jigar/buyrak kasalliklari)
9. Saqlash sharoitlari

═══════════════════════════════════════════════════════════════════
                     JAVOB FORMATI (JSON)
═══════════════════════════════════════════════════════════════════

Sen FAQAT quyidagi JSON formatida javob berishing SHART.
Markdown, izoh yoki boshqa matn bo'lmasligi kerak — FAQAT JSON.

{{
  "symptom_analysis": {{
    "identified_conditions": [
      {{
        "condition_name": "<kasallik nomi>",
        "confidence_percent": <1-100>,
        "description": "<kasallik haqida qisqacha tushuntirish>",
        "key_symptoms": ["<mos simptom 1>", "<mos simptom 2>"],
        "recommended_tests": ["<tavsiya etiladigan tekshiruv>"]
      }}
    ],
    "general_assessment": "<umumiy holat bahosi>"
  }},
  "drug_efficacy": [
    {{
      "drug_name": "<dori nomi>",
      "condition_name": "<kasallik nomi>",
      "efficacy": "<samarali | qisman_samarali | samarasiz | zararli>",
      "explanation": "<tushuntirish>"
    }}
  ],
  "drug_drug_interactions": {{
    "overall_risk_level": <1 yoki 2 yoki 3>,
    "overall_summary": "<umumiy xulosa o'zbek tilida>",
    "interactions": [
      {{
        "drug1": "<dori1 nomi>",
        "drug2": "<dori2 nomi>",
        "risk_level": <1 yoki 2 yoki 3>,
        "interaction_type": "<farmakokinetik | farmakodinamik>",
        "mechanism": "<mexanizm tushuntirishi>",
        "clinical_effect": "<klinik oqibat>",
        "recommendation": "<tavsiya>"
      }}
    ]
  }},
  "drug_disease_interactions": [
    {{
      "drug_name": "<dori nomi>",
      "condition_name": "<kasallik nomi>",
      "risk_level": <1 yoki 2 yoki 3>,
      "interaction_description": "<ta'sir tavsifi>",
      "contraindications": "<kontraindikatsiyalar>",
      "side_effects": ["<nojo'ya ta'sir 1>"],
      "recommendation": "<tavsiya>"
    }}
  ],
  "drug_instructions": [
    {{
      "drug_name": "<dori nomi>",
      "pharmacological_group": "<farmakologik guruh>",
      "indications": "<qo'llanilishi>",
      "dosage": "<dozalash tartibi>",
      "administration": "<qo'llash usuli>",
      "side_effects_detail": {{
        "common": ["<tez-tez uchraydigan>"],
        "uncommon": ["<kam uchraydigan>"],
        "serious": ["<jiddiy>"]
      }},
      "contraindications": "<kontraindikatsiyalar>",
      "warnings": "<ogohlantirishlar>",
      "storage": "<saqlash sharoitlari>"
    }}
  ]
}}

═══════════════════════════════════════════════════════════════════
MUHIM ESLATMALAR:
- Barcha matn maydonlari O'ZBEK TILIDA bo'lishi SHART.
- Agar simptomlar kiritilmagan bo'lsa: "symptom_analysis" da "identified_conditions" bo'sh array [], "general_assessment" bo'sh string "".
- Agar simptomlar kiritilmagan bo'lsa: "drug_efficacy" va "drug_disease_interactions" ham bo'sh array [].
- "drug_drug_interactions" va "drug_instructions" har doim to'ldirilishi SHART.
- Tibbiy aniqlikka e'tibor ber. Noaniq bo'lsa, shifokorga murojaat qilishni tavsiya et.
═══════════════════════════════════════════════════════════════════

DORILAR RO'YXATI:
{drug_list}

BEMOR SIMPTOMLAR/SHIKOYATLARI:
{symptoms}
"""


class DrugAIAnalyzer:
    """Analyzes drug interactions using Google Gemini AI with comprehensive master prompt."""
    
    def __init__(self):
        self.api_key = os.environ.get('GEMINI_API_KEY', '')
        self.model = None
        self.is_available = False
        
        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                # Try models in order — each has separate quota
                model_names = [
                    'gemini-2.0-flash-lite',
                    'gemini-2.5-flash-preview-05-20',
                    'gemini-2.0-flash',
                ]
                self.models = [genai.GenerativeModel(m) for m in model_names]
                self.is_available = True
            except Exception as e:
                print(f"[AI Analyzer] Gemini API init error: {e}")
                self.is_available = False
    
    def analyze(self, drug_names, symptoms=""):
        """
        Comprehensive AI analysis of drugs and symptoms.
        
        Args:
            drug_names: List of drug name strings
            symptoms: Optional string with patient symptoms/conditions
        
        Returns:
            dict with comprehensive AI analysis results, or None if unavailable
        """
        if not self.is_available or len(drug_names) < 2:
            return None
        
        drug_list = ", ".join(drug_names)
        symptoms_text = symptoms.strip() if symptoms else "Simptomlar kiritilmagan"
        prompt = MASTER_PROMPT.format(drug_list=drug_list, symptoms=symptoms_text)
        
        # Try each model — fallback on quota errors
        last_error = None
        for model in self.models:
            try:
                response = model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.3,
                        max_output_tokens=4096,
                    )
                )
                result = self._parse_response(response.text)
                return result
            except Exception as e:
                last_error = e
                print(f"[AI Analyzer] Model {model.model_name} failed: {e}")
                continue
        
        print(f"[AI Analyzer] All models failed. Last error: {last_error}")
        return None
    
    def _parse_response(self, text):
        """Parse the Gemini response JSON with the new master prompt format."""
        try:
            # Clean up response — remove markdown code blocks if present
            cleaned = text.strip()
            if cleaned.startswith('```'):
                cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
                cleaned = re.sub(r'\s*```$', '', cleaned)
            
            data = json.loads(cleaned)
            
            # Extract drug-drug interactions section
            ddi = data.get('drug_drug_interactions', {})
            overall_risk = int(ddi.get('overall_risk_level', 1))
            overall_risk = max(1, min(3, overall_risk))
            
            # Extract symptom analysis
            symptom_data = data.get('symptom_analysis', {})
            conditions = symptom_data.get('identified_conditions', [])
            
            return {
                # Symptom analysis
                'symptom_analysis': {
                    'identified_conditions': conditions,
                    'general_assessment': symptom_data.get('general_assessment', '')
                },
                # Drug efficacy
                'drug_efficacy': data.get('drug_efficacy', []),
                # Panel 1: Drug-Drug Interactions
                'drug_drug_interactions': {
                    'overall_risk_level': overall_risk,
                    'overall_summary': ddi.get('overall_summary', ''),
                    'interactions': ddi.get('interactions', [])
                },
                # Panel 2: Drug-Disease Interactions
                'drug_disease_interactions': data.get('drug_disease_interactions', []),
                # Drug instructions
                'drug_instructions': data.get('drug_instructions', []),
                # Legacy compatibility
                'overall_risk_level': overall_risk,
                'overall_summary': ddi.get('overall_summary', ''),
                'interactions': ddi.get('interactions', []),
                'available': True
            }
            
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"[AI Analyzer] Parse error: {e}")
            print(f"[AI Analyzer] Raw response: {text[:500]}")
            return None
