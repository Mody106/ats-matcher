import streamlit as st
import PyPDF2
import re
import pandas as pd
import altair as alt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Smart ATS Resume Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 1.8rem;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.10);
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        color: #f8fafc;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 1rem;
    }
    .stButton > button {
        background: linear-gradient(90deg, #2563eb, #4f46e5);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
        font-weight: 600;
    }
    .stButton > button:hover {
        opacity: 0.95;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


def extract_text_from_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content + " "
    return text


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s\+\#]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def calculate_match(cv_text, jd_text):
    if not cv_text or not jd_text:
        return 0.0
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform([cv_text, jd_text])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(score) * 100, 2)


def analyze_keywords(cv_text, jd_text, display_limit=15):
    if not jd_text:
        return [], [], 0, 0
    vectorizer = TfidfVectorizer(stop_words='english', max_features=60)
    vectorizer.fit([jd_text])
    jd_keywords = [w for w in vectorizer.get_feature_names_out() if len(w) > 2]
    cv_words = set(cv_text.split())

    all_matched = [w for w in jd_keywords if w in cv_words]
    all_missing = [w for w in jd_keywords if w not in cv_words]

    return (
        all_matched[:display_limit],
        all_missing[:display_limit],
        len(all_matched),
        len(all_missing),
    )


st.markdown("""
<div class="main-header">
    <h1>🎯 Smart ATS Resume Matcher</h1>
    <p>قارن سيرتك الذاتية بوصف الوظيفة واحسب نسبة التطابق واكتشف الكلمات المفتاحية الناقصة.</p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("1️⃣ ارفع ملف الـ CV (PDF)")
    uploaded_cv = st.file_uploader("اختر ملف الـ CV بصيغة PDF", type=["pdf"])

with col2:
    st.subheader("2️⃣ أدخل وصف الوظيفة (Job Description)")
    jd_input = st.text_area("الصق وصف الوظيفة هنا...", height=210)

if st.button("تحليل التطابق 🚀", use_container_width=True):
    if uploaded_cv is not None and jd_input.strip() != "":
        with st.spinner("جاري تحليل الـ CV ومقارنته بوصف الوظيفة..."):
            raw_cv = extract_text_from_pdf(uploaded_cv)
            clean_cv = clean_text(raw_cv)
            clean_jd = clean_text(jd_input)

            if not clean_cv:
                st.error("تعذّر استخراج نص واضح من ملف الـ PDF. تأكد أنه ملف نصي وليس صورة ممسوحة ضوئياً.")
            else:
                match_score = calculate_match(clean_cv, clean_jd)
                matched_words, missing_words, matched_count, missing_count = analyze_keywords(
                    clean_cv, clean_jd, display_limit=15
                )

                st.divider()
                st.subheader("📊 نتيجة التحليل")

                m1, m2, m3 = st.columns(3)
                m1.metric("نسبة التطابق (ATS Score)", f"{match_score}%")
                m2.metric("كلمات مطابقة ظاهرة", matched_count)
                m3.metric("كلمات مفتاحية ناقصة", missing_count)

                st.progress(min(max(int(match_score), 0), 100))

                if match_score >= 75:
                    st.success("تطابق ممتاز! الـ CV قوي جداً لهذه الوظيفة.")
                elif match_score >= 50:
                    st.warning("تطابق متوسط — إضافة بعض الكلمات المفتاحية المناسبة هترفع فرصتك.")
                else:
                    st.error("تطابق منخفض — يفضّل مراجعة الكلمات المفتاحية والمشاريع المرتبطة بالوظيفة.")

                res_left, res_right = st.columns([1.2, 1], gap="large")

                with res_left:
                    st.markdown("#### 🔍 كلمات مفتاحية ناقصة في الـ CV")
                    if missing_words:
                        st.markdown(" ".join([f"`{word}`" for word in missing_words]))
                    else:
                        st.info("ممتاز! أغلب الكلمات الأساسية موجودة.")

                    st.markdown("#### ✅ كلمات مفتاحية موجودة في الـ CV")
                    if matched_words:
                        st.markdown(" ".join([f"`{word}`" for word in matched_words]))
                    else:
                        st.info("لم يتم رصد كلمات مشتركة واضحة بعد.")

                with res_right:
                    st.markdown("#### 📈 مقارنة سريعة للكلمات")
                    chart_df = pd.DataFrame({
                        "النوع": ["كلمات موجودة", "كلمات ناقصة"],
                        "العدد": [matched_count, missing_count]
                    })
                    chart = (
                        alt.Chart(chart_df)
                        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=56)
                        .encode(
                            x=alt.X("النوع:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("العدد:Q", title="العدد"),
                            color=alt.Color(
                                "النوع:N",
                                scale=alt.Scale(
                                    domain=["كلمات موجودة", "كلمات ناقصة"],
                                    range=["#22c55e", "#f59e0b"]
                                ),
                                legend=None
                            ),
                            tooltip=["النوع", "العدد"]
                        )
                        .properties(height=250)
                        .configure_view(strokeWidth=0)
                    )
                    st.altair_chart(chart, use_container_width=True)
    else:
        st.warning("من فضلك ارفع ملف الـ CV وأدخل وصف الوظيفة أولاً.")