import json
import os
import re
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", None)
client = OpenAI(api_key=api_key) if api_key else None

st.set_page_config(page_title="LexiScore", page_icon="📝", layout="wide")

st.markdown(
    """
    <div style="display:flex;align-items:center;gap:14px;margin-bottom:4px;">
        <div style="
            font-size:2.1rem;
            font-weight:800;
            letter-spacing:-0.5px;
            background:linear-gradient(90deg,#22d3ee 0%,#8b5cf6 52%,#d946ef 100%);
            -webkit-background-clip:text;
            -webkit-text-fill-color:transparent;
            line-height:1.1;
        ">LexiScore</div>
        <div style="
            font-size:0.78rem;
            font-weight:600;
            letter-spacing:0.14em;
            text-transform:uppercase;
            color:#9ca3af;
            border-left:1px solid #374151;
            padding-left:12px;
        ">Smart Writing Assessment • A2 Analytic Rubric</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("Öğrenci metnini girin; her görevde kelime sayımı, 5 ölçütlü A2 analitik rubrik puanı, seviye konumu ve geri bildirim alın.")

st.sidebar.header("⚙️ Ayarlar")
model_name = st.sidebar.selectbox(
    "Model",
    options=["gpt-6.1-terra", "gpt-6-luna", "gpt-6.1-sol"],
    index=0,
)
custom_model = st.sidebar.text_input("Özel model ID (opsiyonel)", value="")
active_model = custom_model.strip() or model_name

task_prompt = st.sidebar.text_input(
    "Görev yönergesi (opsiyonel)",
    placeholder="Boş bırakılırsa metnin iletişim amacına göre değerlendirilir",
)
student_name = st.sidebar.text_input("Öğrenci (opsiyonel)", value="")

if not client:
    st.error("OPENAI_API_KEY bulunamadı. Yerelde .env dosyasına ekleyin veya Secrets tanımlayın.")
    st.stop()

if "results" not in st.session_state:
    st.session_state.results = []

RUBRIC_DESCRIPTORS = {
    "task_achievement": {
        "title": "1. Görev Başarımı (Task Achievement)",
        4: "Görev gerekliliklerinin tamamını karşılar; iletişim amacı açık ve süreklidir.",
        3: "Görevin ana gerekliliklerini karşılar; amaç genellikle açıktır; bazı ayrıntılar yetersizdir.",
        2: "Görevi kısmen karşılar; önemli unsurlar eksiktir veya amaç tutarsızdır.",
        1: "Çok sınırlı yanıt; iletişim amacı büyük ölçüde belirsizdir.",
        0: "Görev hiç yapılmamıştır.",
    },
    "vocabulary": {
        "title": "2. Kelime Dağarcığı (Vocabulary Range & Appropriacy)",
        4: "Günlük hayata uygun yeterli kelime çeşitliliği; az tekrar; çoğunlukla doğru kullanım.",
        3: "Temel düzeyde uygun kelime kullanımı; belirgin tekrarlar; bazı yanlış seçimler olsa da anlam açık.",
        2: "Sınırlı kelime bilgisi; sık tekrar; yanlış kullanımlar anlamı zorlaştırır.",
        1: "Çok sınırlı kelime bilgisi; sık yanlış kullanım anlamayı zorlaştırır.",
        0: "Kelime kullanımı yetersiz veya büyük ölçüde anlaşılmaz.",
    },
    "sentence_structure": {
        "title": "3. Cümle Yapısı (Sentence Structure)",
        4: "Çoğunlukla doğru basit cümleler; ara sıra başarılı bileşik cümleler.",
        3: "Basit cümle yapıları; bazı hatalar anlamı bozmaz.",
        2: "Sık yapısal hatalar; anlam zaman zaman belirsizdir.",
        1: "Sürekli yapısal problemler anlamayı ciddi şekilde zorlaştırır.",
        0: "Cümle yapısı kontrolü yoktur.",
    },
    "grammar": {
        "title": "4. Dilbilgisel Doğruluk (Grammatical Accuracy)",
        4: "Küçük dilbilgisi hataları (zaman, özne-yüklem uyumu, artikeller) iletişimi bozmaz.",
        3: "Belirgin dilbilgisi hataları vardır ancak genel anlam açıktır.",
        2: "Sık hatalar bazen anlamı etkiler.",
        1: "Sürekli hatalar iletişimi ciddi şekilde zorlaştırır.",
        0: "Dilbilgisi büyük ölçüde anlaşılmazdır.",
    },
    "coherence": {
        "title": "5. Tutarlılık ve Organizasyon (Coherence & Organization)",
        4: "Fikirler mantıklı şekilde düzenlenmiştir; temel bağlaçlar (ve, ama, çünkü) doğru kullanılır.",
        3: "Genel olarak düzen vardır; bağlaçlar sınırlı veya bazen hatalıdır.",
        2: "Zayıf organizasyon; bağlaçlar az veya yanlış kullanılmıştır.",
        1: "Zayıf yapı; fikirler arasında bağlantı çok azdır.",
        0: "Hiçbir tutarlılık veya organizasyon yoktur.",
    },
}

BAND_ROWS = [
    ("18–20", "A", "Mükemmel", 18, 20),
    ("15–17", "B", "İyi", 15, 17),
    ("11–14", "C", "Gelişmekte", 11, 14),
    ("7–10", "D", "Başlangıç", 7, 10),
    ("0–6", "E", "Yetersiz", 0, 6),
]


def count_text_metrics(text: str) -> dict:
    """Her görev için standart kelime, benzersiz kelime, cümle ve karakter sayımı üretir."""
    cleaned = text.strip()
    tokens = re.findall(r"\b[\w’'-]+\b", cleaned, flags=re.UNICODE)
    word_count = len(tokens)
    unique_words = len({t.lower() for t in tokens})
    sentences = [s for s in re.split(r"[.!?]+", cleaned) if s.strip()]
    sentence_count = len(sentences) if cleaned else 0
    char_count = len(cleaned)

    if word_count < 30:
        length_status = "30 altı (kısa)"
    elif word_count <= 60:
        length_status = "30–60 (hedef aralık)"
    else:
        length_status = "60 üstü (cezasız)"

    return {
        "word_count": word_count,
        "unique_words": unique_words,
        "sentence_count": sentence_count,
        "char_count": char_count,
        "length_status": length_status,
    }


def score_to_cefr_band(total: int):
    for aralik, harf, etiket, alt, ust in BAND_ROWS:
        if alt <= total <= ust:
            return aralik, harf, etiket
    return "0–6", "E", "Yetersiz"


def cap_task_achievement_by_length(ta_score: int, word_count: int) -> int:
    """Kelime sayısı kuralını Task Achievement içinde uygular; >50 kelimede puan kırmaz."""
    ta_score = max(0, min(4, int(ta_score)))
    if word_count == 0:
        return 0
    if word_count < 15:
        return min(ta_score, 1)
    if word_count < 30:
        return min(ta_score, 2)
    return ta_score


def evaluate_with_rubric(text: str, model: str, task_desc: str, metrics: dict):
    word_count = metrics["word_count"]

    schema_format = {
        "type": "json_schema",
        "name": "a2_rubric_evaluation",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "task_achievement": {"type": "integer", "minimum": 0, "maximum": 4},
                "vocabulary": {"type": "integer", "minimum": 0, "maximum": 4},
                "sentence_structure": {"type": "integer", "minimum": 0, "maximum": 4},
                "grammar": {"type": "integer", "minimum": 0, "maximum": 4},
                "coherence": {"type": "integer", "minimum": 0, "maximum": 4},
                "strength_note": {"type": "string"},
                "main_problem": {"type": "string"},
                "solution_note": {"type": "string"},
                "example_fix": {"type": "string"},
                "extra_tip": {"type": "string"},
                "mini_task": {"type": "string"},
            },
            "required": [
                "task_achievement",
                "vocabulary",
                "sentence_structure",
                "grammar",
                "coherence",
                "strength_note",
                "main_problem",
                "solution_note",
                "example_fix",
                "extra_tip",
                "mini_task",
            ],
        },
    }

    system_prompt = """
Sen ortaokul EFL (TBLT) bağlamında CEFR A2 yazma değerlendirmesi yapan deneyimli bir öğretmensin.
ÖNEMLİ KURAL: Görev yönergesi boş veya belirsiz olsa bile ASLA "görev yönergesi paylaşılmadığı için değerlendirilemedi" deme. Metnin içeriğinden (örneğin günlük internet kullanımı) yola çıkarak doğrudan ve tam puanlama yap.

Her ölçütü 0-4 arası puanla:
1. task_achievement: Görev/iletişim amacı ve uzunluk yeterliliği (hedef 30-60 kelime; <30 kelimede en fazla 2, <15 kelimede en fazla 1; >50 kelimede ASLA puan kırma).
2. vocabulary: Günlük hayata uygunluk, çeşitlilik, tekrar ve doğruluk.
3. sentence_structure: A2 basit cümleler ve ara sıra başarılı bileşik cümleler.
4. grammar: A2 beklentilerine göre zaman, özne-yüklem uyumu, artikeller, büyük harf.
5. coherence: Fikir düzeni ve temel bağlaçlar (and, but, because).

Geri bildirim alanlarını Türkçe, A2 dostu, net ve somut yaz:
- strength_note: Güçlü yön (ör. günlük hayat bağlantısı).
- main_problem: Ana problem (kısa ve net).
- solution_note: Çözüm adımı.
- example_fix: Metinden alınan gerçek bir hataya dayalı "❌ ... ✔️ ..." karşılaştırması.
- extra_tip: Ek dilbilgisi/yazım uyarısı ("❌ ... ✔️ ...").
- mini_task: Öğrencinin hemen yapabileceği 1 cümlelik pratik görev.
"""

    user_content = (
        f"Task prompt: {task_desc.strip() if task_desc.strip() else 'Infer from student text (e.g., daily internet/life writing)'}\n"
        f"Word count: {word_count} (Unique words: {metrics['unique_words']}, Sentences: {metrics['sentence_count']}, Status: {metrics['length_status']})\n"
        f"Student text:\n{text}"
    )

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        text={"format": schema_format},
    )

    data = json.loads(response.output_text)

    ta_final = cap_task_achievement_by_length(data["task_achievement"], word_count)
    vocab = max(0, min(4, int(data["vocabulary"])))
    sent = max(0, min(4, int(data["sentence_structure"])))
    gram = max(0, min(4, int(data["grammar"])))
    coh = max(0, min(4, int(data["coherence"])))

    total = ta_final + vocab + sent + gram + coh
    band_range, grade, band_label = score_to_cefr_band(total)

    return {
        "task_achievement": ta_final,
        "task_achievement_raw": int(data["task_achievement"]),
        "vocabulary": vocab,
        "sentence_structure": sent,
        "grammar": gram,
        "coherence": coh,
        "total_score": total,
        "grade": grade,
        "band_range": band_range,
        "band_label": band_label,
        "strength_note": data["strength_note"],
        "main_problem": data["main_problem"],
        "solution_note": data["solution_note"],
        "example_fix": data["example_fix"],
        "extra_tip": data["extra_tip"],
        "mini_task": data["mini_task"],
        "model": model,
    }


text = st.text_area("Student Writing", height=200)

# Metin girildiği anda canlı kelime sayımı önizlemesi
live_metrics = count_text_metrics(text)
st.caption(
    f"Canlı Sayım — Kelime: **{live_metrics['word_count']}** | "
    f"Benzersiz Kelime: **{live_metrics['unique_words']}** | "
    f"Cümle: **{live_metrics['sentence_count']}** | "
    f"Karakter: **{live_metrics['char_count']}** | "
    f"Durum: **{live_metrics['length_status']}**"
)

if st.button("Evaluate with AI"):
    if not text.strip():
        st.warning("Lütfen önce bir metin girin.")
    else:
        try:
            metrics = count_text_metrics(text)
            with st.spinner("Rubriğe göre değerlendiriliyor..."):
                res = evaluate_with_rubric(text, active_model, task_prompt, metrics)

            if metrics["word_count"] < 30:
                st.warning(
                    f"Metin {metrics['word_count']} kelime (30 altı). Uzunluk etkisi Görev Başarımı ölçütüne yansıtıldı "
                    f"({res['task_achievement_raw']}/4 → {res['task_achievement']}/4)."
                )
            elif metrics["word_count"] > 50:
                st.info(f"Metin {metrics['word_count']} kelime (50 üstü — puan kırılmadı).")

            st.subheader("📊 Rubrik Puanları ve A2 Seviye Konumu")
            st.markdown(
                f"### Toplam Puan: **{res['total_score']} / 20** — "
                f"**Not: {res['grade']} ({res['band_label']})** — "
                f"**Kelime Sayısı: {metrics['word_count']}**"
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Kelime Sayısı", metrics["word_count"])
            m2.metric("Benzersiz Kelime", metrics["unique_words"])
            m3.metric("Cümle Sayısı", metrics["sentence_count"])
            m4.metric("Uzunluk Durumu", metrics["length_status"])

            for key in [
                "task_achievement",
                "vocabulary",
                "sentence_structure",
                "grammar",
                "coherence",
            ]:
                puan = res[key]
                desc = RUBRIC_DESCRIPTORS[key]
                st.markdown(f"**{desc['title']}** — Puan: **{puan} / 4**")
                st.caption(desc[puan])

            st.markdown("#### Not Dönüşümü (A–E)")
            band_df = pd.DataFrame(
                [
                    {
                        "Durum": "👉 Bulunduğu Düzey" if harf == res["grade"] else "",
                        "Puan Aralığı": aralik,
                        "Not": harf,
                        "Düzey": etiket,
                    }
                    for aralik, harf, etiket, _, _ in BAND_ROWS
                ]
            )
            st.table(band_df)

            st.subheader("💬 Geri Bildirim")
            st.markdown(
                f"👍 {res['strength_note']}\n\n"
                f"🔧 **Ana problem:** {res['main_problem']}\n\n"
                f"📌 **Çözüm:** {res['solution_note']}\n\n"
                f"✔️ **Örnek:** {res['example_fix']}\n\n"
                f"📌 **Ayrıca:** {res['extra_tip']}\n\n"
                f"🎯 **Mini görev:** {res['mini_task']}"
            )

            feedback_summary = (
                f"👍 {res['strength_note']} | 🔧 {res['main_problem']} | "
                f"📌 {res['solution_note']} | ✔️ {res['example_fix']} | 🎯 {res['mini_task']}"
            )
            st.session_state.results.append(
                {
                    "student": student_name.strip() or f"Entry_{len(st.session_state.results) + 1}",
                    "text": text,
                    "feedback": feedback_summary,
                    **metrics,
                    **res,
                }
            )
        except Exception as e:
            st.error(f"Değerlendirme hatası: {e}")

if st.session_state.results:
    st.subheader("📋 Değerlendirme Kayıtları")
    df = pd.DataFrame(st.session_state.results)
    st.dataframe(
        df[
            [
                "student",
                "model",
                "word_count",
                "unique_words",
                "sentence_count",
                "length_status",
                "task_achievement",
                "vocabulary",
                "sentence_structure",
                "grammar",
                "coherence",
                "total_score",
                "grade",
                "feedback",
            ]
        ]
    )
    st.download_button(
        "📥 CSV İndir",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="lexiscore_rubric_results.csv",
        mime="text/csv",
    )
