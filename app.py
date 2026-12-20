import json
import os
import streamlit as st
import pandas as pd
import plotly.express as px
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
st.write("Öğrenci metnini girin; 5 ölçütlü A2 analitik rubriğe göre puan ve geri bildirim alın.")

st.sidebar.header("⚙️ Ayarlar")
model_name = st.sidebar.selectbox(
    "Model",
    options=["gpt-6.1", "gpt-6.1-terra", "gpt-6-luna"],
    index=0,
)
custom_model = st.sidebar.text_input("Özel model ID (opsiyonel)", value="")
active_model = custom_model.strip() or model_name

task_prompt = st.sidebar.text_input("Görev yönergesi (opsiyonel)", placeholder="Örn. Introduce yourself and your weekend")
student_name = st.sidebar.text_input("Öğrenci (opsiyonel)", value="")

if not client:
    st.error("OPENAI_API_KEY bulunamadı. Yerelde .env dosyasına ekleyin veya Secrets tanımlayın.")
    st.stop()

if "results" not in st.session_state:
    st.session_state.results = []


def score_to_cefr_grade(total: int) -> str:
    if total >= 18:
        return "A"
    if total >= 15:
        return "B"
    if total >= 11:
        return "C"
    if total >= 7:
        return "D"
    return "E"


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


def evaluate_with_rubric(text: str, model: str, task_desc: str):
    word_count = len(text.strip().split())

    schema = {
        "type": "json_schema",
        "json_schema": {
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
                    "feedback_tr": {"type": "string"},
                },
                "required": [
                    "task_achievement",
                    "vocabulary",
                    "sentence_structure",
                    "grammar",
                    "coherence",
                    "feedback_tr",
                ],
            },
        },
    }

    system_prompt = """
Sen ortaokul EFL (TBLT) bağlamında CEFR A2 yazma değerlendirmesi yapan deneyimli bir öğretmensin.
Her ölçütü 0-4 arası puanla:
1. task_achievement (Görev Başarımı): Görev yönergesine uygunluk ve uzunluk yeterliliği BURADA değerlendirilir.
   - Hedef aralık 30-60 kelimedir.
   - 30 kelimenin altındaysa kapsam/uzunluk eksikliği nedeniyle puanı düşür (en fazla 2; <15 kelimede en fazla 1).
   - 50 kelimenin üzerindeyse uzunluk yüzünden ASLA puan kırma.
2. vocabulary (Kelime Dağarcığı): Günlük hayata uygunluk, çeşitlilik, tekrar ve doğruluk.
3. sentence_structure (Cümle Yapısı): A2 basit cümleler ve ara sıra başarılı bileşik cümleler; A2 üstü yapılar zorunlu değil.
4. grammar (Dilbilgisel Doğruluk): A2 beklentilerine göre zaman, özne-yüklem uyumu ve artikeller.
5. coherence (Tutarlılık ve Organizasyon): Dilbilgisinden bağımsız fikir düzeni ve temel bağlaçlar.

feedback_tr alanında (4-6 cümle, A2 dostu, yapıcı) hataları açıkla ve gelişim ipuçları ver.
"""

    user_content = f"Task prompt: {task_desc or 'Not specified'}\nWord count: {word_count}\nStudent text:\n{text}"

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        text={"format": schema},
    )

    data = json.loads(response.output_text)

    ta_final = cap_task_achievement_by_length(data["task_achievement"], word_count)
    vocab = max(0, min(4, int(data["vocabulary"])))
    sent = max(0, min(4, int(data["sentence_structure"])))
    gram = max(0, min(4, int(data["grammar"])))
    coh = max(0, min(4, int(data["coherence"])))

    total = ta_final + vocab + sent + gram + coh
    grade = score_to_cefr_grade(total)

    return {
        "task_achievement": ta_final,
        "task_achievement_raw": int(data["task_achievement"]),
        "vocabulary": vocab,
        "sentence_structure": sent,
        "grammar": gram,
        "coherence": coh,
        "total_score": total,
        "grade": grade,
        "word_count": word_count,
        "feedback": data["feedback_tr"],
        "model": model,
    }


text = st.text_area("Student Writing", height=200)

if st.button("Evaluate with AI"):
    if not text.strip():
        st.warning("Lütfen önce bir metin girin.")
    else:
        try:
            with st.spinner("Rubriğe göre değerlendiriliyor..."):
                res = evaluate_with_rubric(text, active_model, task_prompt)

            if res["word_count"] < 30:
                st.warning(
                    f"Metin {res['word_count']} kelime (30 altı). Uzunluk etkisi Görev Başarımı ölçütüne yansıtıldı "
                    f"({res['task_achievement_raw']}/4 -> {res['task_achievement']}/4)."
                )
            elif res["word_count"] > 60:
                st.info(
                    f"Metin {res['word_count']} kelime (60 üstü, ancak 50+ için puan kırılmadı)."
                )

            st.subheader("📊 Rubrik Sonucu")
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Görev Başarımı", f"{res['task_achievement']}/4")
            c2.metric("Kelime", f"{res['vocabulary']}/4")
            c3.metric("Cümle Yapısı", f"{res['sentence_structure']}/4")
            c4.metric("Dilbilgisi", f"{res['grammar']}/4")
            c5.metric("Tutarlılık", f"{res['coherence']}/4")
            c6.metric("Toplam / Not", f"{res['total_score']}/20 ({res['grade']})")

            st.markdown(f"**Geri Bildirim:** {res['feedback']}")

            st.session_state.results.append({
                "student": student_name.strip() or f"Entry_{len(st.session_state.results) + 1}",
                "text": text,
                **res,
            })
        except Exception as e:
            st.error(f"Değerlendirme hatası: {e}")

if st.session_state.results:
    st.subheader("📈 Değerlendirme Özeti")
    df = pd.DataFrame(st.session_state.results)

    fig_score = px.histogram(df, x="total_score", nbins=10, title="Toplam Puan Dağılımı (0–20)")
    st.plotly_chart(fig_score, width="stretch")

    fig_grade = px.histogram(df, x="grade", title="CEFR Not Dağılımı (A–E)")
    st.plotly_chart(fig_grade, width="stretch")

    st.dataframe(
        df[[
            "student", "model", "word_count", "task_achievement", "vocabulary",
            "sentence_structure", "grammar", "coherence", "total_score", "grade", "feedback"
        ]]
    )

    st.download_button(
        "📥 CSV İndir",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="lexiscore_rubric_results.csv",
        mime="text/csv",
    )
