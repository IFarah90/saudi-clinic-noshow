"""Mawid: a bilingual demo that ranks clinic appointments by no-show risk."""

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score

import data
import model as ml

TEXT = {
    "ar": {
        "title": "موعد",
        "subtitle": "مين ممكن يفوّت موعده، وبمين نبدأ التذكير؟",
        "calendar": "سنة من المواعيد",
        "calendar_help": "كل مربع يوم عمل. اللون الأغمق يعني غيابًا أكثر، والإطار البنفسجي يعني رمضان.",
        "date": "التاريخ",
        "notice": "نموذج تجريبي ببيانات غير حقيقية، ولا يمثل إحصاءات فعلية عن السعودية.",
        "filters": "الفلاتر",
        "all": "الكل",
        "city": "المدينة",
        "specialty": "التخصص",
        "tabs": ["نظرة عامة", "أولوية التذكير", "أداء الموديل", "عن المشروع"],
        "appointments": "المواعيد",
        "missed": "المواعيد الفائتة",
        "rate": "نسبة الغياب",
        "ramadan_rate": "نسبة الغياب في رمضان",
        "by_month": "نسبة الغياب حسب الشهر",
        "by_day": "نسبة الغياب حسب اليوم",
        "by_lead": "نسبة الغياب حسب مدة الانتظار",
        "month": "الشهر",
        "weekday": "اليوم",
        "lead": "أيام بين الحجز والموعد",
        "empty": "ما فيه مواعيد تطابق الفلاتر. غيّر المدينة أو التخصص.",
        "pick_day": "يوم العمل",
        "capacity": "كم مريض يقدر الفريق يتواصل معه؟",
        "priority_help": "المواعيد مرتبة من الأعلى احتمالًا للغياب. الموديل ما تدرب على هذي الأيام.",
        "time": "الوقت",
        "patient": "رقم المريض",
        "risk": "احتمال الغياب",
        "reasons": "أسباب رفعت الاحتمال",
        "no_reason": "لا يوجد سبب بارز",
        "download": "تحميل القائمة",
        "contact_share": "نسبة المواعيد اللي نتواصل مع أصحابها",
        "precision": "الدقة (Precision)",
        "recall": "التغطية (Recall)",
        "auc": "ROC AUC",
        "ap": "Average precision",
        "capacity_result": "لو تواصل الفريق مع {contacted:,} موعد، بيوصل إلى {caught:,} من أصل {total:,} غياب. الاختيار العشوائي يوصل تقريبًا إلى {random:,}.",
        "all_data": "أرقام هذي الصفحة لكل المدن والتخصصات في فترة الاختبار: {start} إلى {end}.",
        "calibration": "هل الاحتمالات واقعية؟",
        "calibration_help": "كل ما قربت النقاط من الخط، صارت الاحتمالات أقرب للواقع.",
        "predicted": "الاحتمال المتوقع",
        "actual": "نسبة الغياب الفعلية",
        "about": """
**الهدف:** مساعدة العيادة تعرف بمين تبدأ في التذكير.

- **البيانات:** مولّدة بالكامل بالكود. تأثير رمضان والخميس ومدة الانتظار افتراضات، مو نتائج دراسة.
- **الموديل:** Logistic Regression، يتدرب على الأشهر الأولى ويُختبر على الأحدث.
- **العدالة:** المدينة تظهر في الفلاتر فقط، وما تدخل في التوقع. لكن العمر والمسافة يدخلون، ولازم تُراجع عدالتهم قبل أي استخدام فعلي.
- **الحدود:** للتنظيم والتذكير فقط. لا يستخدم لإلغاء موعد أو رفض مريض أو لأي قرار طبي.
- **قبل الاستخدام الفعلي:** يحتاج بيانات العيادة نفسها، وموافقة الجهة، واستضافة مناسبة، ومراجعة متطلبات حماية البيانات.
""",
    },
    "en": {
        "title": "Mawid",
        "subtitle": "Who might miss their appointment, and whom should we remind first?",
        "calendar": "A year of appointments",
        "calendar_help": "Each square is a working day. Darker means more no-shows, and a violet outline marks Ramadan.",
        "date": "Date",
        "notice": "Demo with synthetic data. It does not represent real statistics about Saudi Arabia.",
        "filters": "Filters",
        "all": "All",
        "city": "City",
        "specialty": "Specialty",
        "tabs": ["Overview", "Reminder priority", "Model performance", "About"],
        "appointments": "Appointments",
        "missed": "Missed appointments",
        "rate": "No-show rate",
        "ramadan_rate": "No-show rate in Ramadan",
        "by_month": "No-show rate by month",
        "by_day": "No-show rate by weekday",
        "by_lead": "No-show rate by waiting time",
        "month": "Month",
        "weekday": "Weekday",
        "lead": "Days between booking and visit",
        "empty": "No appointments match these filters. Change the city or specialty.",
        "pick_day": "Working day",
        "capacity": "How many patients can the team contact?",
        "priority_help": "Sorted by highest no-show risk. The model was not trained on these days.",
        "time": "Time",
        "patient": "Patient ID",
        "risk": "No-show risk",
        "reasons": "What raised the risk",
        "no_reason": "Nothing stands out",
        "download": "Download list",
        "contact_share": "Share of appointments contacted",
        "precision": "Precision",
        "recall": "Recall",
        "auc": "ROC AUC",
        "ap": "Average precision",
        "capacity_result": "Contacting {contacted:,} appointments would reach {caught:,} of {total:,} no-shows. A random choice would reach about {random:,}.",
        "all_data": "This page covers all cities and specialties in the test period: {start} to {end}.",
        "calibration": "Are the probabilities realistic?",
        "calibration_help": "The closer the points are to the line, the more realistic the probabilities.",
        "predicted": "Predicted risk",
        "actual": "Actual no-show rate",
        "about": """
**Goal:** help a clinic decide whom to remind first.

- **Data:** fully generated by code. The effects of Ramadan, Thursdays and waiting time are assumptions, not study findings.
- **Model:** logistic regression, trained on earlier months and tested on the most recent ones.
- **Fairness:** city is only a filter and is never used in the prediction. Age and distance are used, and need a fairness review before any real use.
- **Limits:** for scheduling and reminders only. Not for cancelling visits, refusing patients or any medical decision.
- **Before real use:** it needs the clinic's own data, its approval, suitable hosting and a data protection review.
""",
    },
}

ARABIC = {
    "Riyadh": "الرياض", "Jeddah": "جدة", "Dammam": "الدمام",
    "Makkah": "مكة المكرمة", "Madinah": "المدينة المنورة", "Abha": "أبها",
    "Family medicine": "طب الأسرة", "Dental": "الأسنان", "Dermatology": "الجلدية",
    "Pediatrics": "الأطفال", "Cardiology": "القلب",
    "Sunday": "الأحد", "Monday": "الاثنين", "Tuesday": "الثلاثاء",
    "Wednesday": "الأربعاء", "Thursday": "الخميس",
}
REASONS = {
    "log_lead": ("مدة الانتظار", "Waiting time"),
    "age": ("العمر", "Age"),
    "distance_km": ("المسافة", "Distance"),
    "hour": ("وقت الموعد", "Time of day"),
    "is_ramadan": ("رمضان", "Ramadan"),
    "prior_visits": ("عدد الزيارات السابقة", "Number of past visits"),
    "prior_rate": ("غياب سابق", "Past no-shows"),
    "weekday": ("يوم الأسبوع", "Weekday"),
    "specialty": ("التخصص", "Specialty"),
}
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]
INK, MIST, BLUE, VIOLET = "#1B2B4B", "#E6ECF5", "#2F5DA8", "#8B5CC7"

RTL = """
<style>
[data-testid="stMainBlockContainer"], [data-testid="stSidebarContent"] {
  direction: rtl; text-align: right;
}
[data-testid="stSlider"], [data-testid="stDataFrame"], [data-testid="stVegaLiteChart"] {
  direction: ltr;
}
[data-testid="stHeading"] :is(h1, h2, h3) {
  direction: rtl; text-align: right; letter-spacing: 0;
}
[data-testid="stMarkdownContainer"] :is(p, li),
[data-testid="stCaptionContainer"] p { direction: rtl; text-align: right; }
[data-testid="stSlider"] label { direction: rtl; width: 100%; }
</style>
"""


@st.cache_data
def load_data() -> pd.DataFrame:
    return data.generate()


@st.cache_resource
def load_model():
    train_df, test_df = ml.split_by_time(load_data())
    fitted = ml.train(train_df)
    test_df["risk"] = ml.predict(fitted, test_df)
    return test_df, ml.contributions(fitted, train_df, test_df)


def calendar_chart(df):
    """One square per working day: weeks across, Sunday to Thursday down."""
    days = (
        df.groupby(["date", "weekday", "is_ramadan"])["no_show"]
        .agg(rate="mean", visits="size")
        .reset_index()
    )
    since_sunday = (days["date"].dt.day_of_week + 1) % 7
    week = days["date"] - pd.to_timedelta(since_sunday, unit="D")
    days["week"] = week.dt.strftime("%Y-%m-%d")
    days["day"] = days["date"].dt.strftime("%Y-%m-%d")
    days["weekday"] = days["weekday"].map(tr)
    # Label a week with its month only when it holds that month's first Sunday.
    month_label = "toNumber(slice(datum.value, 8)) <= 7 ? slice(datum.value, 5, 7) : ''"
    return (
        alt.Chart(days)
        .mark_rect(cornerRadius=2, strokeWidth=1.5)
        .encode(
            x=alt.X(
                "week:O",
                sort="descending" if lang == "ar" else "ascending",
                title=t["month"],
                axis=alt.Axis(
                    labelExpr=month_label, labelAngle=0, labelOverlap=False,
                    ticks=False, domain=False,
                ),
                scale=alt.Scale(paddingInner=0.18),
            ),
            y=alt.Y(
                "weekday:N",
                sort=[tr(d) for d in WEEKDAYS],
                title=None,
                axis=alt.Axis(
                    orient=SIDE, ticks=False, domain=False, labelOverlap=False,
                    # Fixed room for day names, which were cut off when the chart
                    # was measured before the web font had loaded.
                    minExtent=76,
                ),
                scale=alt.Scale(paddingInner=0.12),
            ),
            color=alt.Color(
                "rate:Q",
                title=t["rate"],
                scale=alt.Scale(domain=[0, 0.4], range=[MIST, INK], clamp=True),
                legend=alt.Legend(orient="bottom", format="%", gradientLength=180),
            ),
            stroke=alt.condition("datum.is_ramadan == 1", alt.value(VIOLET), alt.value(None)),
            tooltip=[
                alt.Tooltip("day:N", title=t["date"]),
                alt.Tooltip("weekday:N", title=t["weekday"]),
                alt.Tooltip("visits:Q", title=t["appointments"]),
                alt.Tooltip("rate:Q", title=t["rate"], format=".0%"),
            ],
        )
        .properties(height=310)
    )


def rate_chart(df, column, label, order):
    if lang == "ar":  # Arabic readers start from the right.
        order = order[::-1]
    grouped = df.groupby(column, observed=True)["no_show"].mean().reset_index()
    return (
        alt.Chart(grouped)
        .mark_bar(color=BLUE, cornerRadiusEnd=3)
        .encode(
            x=alt.X(f"{column}:N", sort=order, title=label, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("no_show:Q", title=None, axis=alt.Axis(format="%", orient=SIDE, tickCount=4)),
            tooltip=[
                alt.Tooltip(f"{column}:N", title=label),
                alt.Tooltip("no_show:Q", title=t["rate"], format=".1%"),
            ],
        )
        .properties(height=260)
    )


st.set_page_config(page_title="Mawid | موعد", page_icon="🗓️", layout="wide")

lang = st.sidebar.radio(
    "اللغة / Language",
    ["ar", "en"],
    format_func={"ar": "العربية", "en": "English"}.get,
    horizontal=True,
)
t = TEXT[lang]
SIDE = "right" if lang == "ar" else "left"
if lang == "ar":
    st.markdown(RTL, unsafe_allow_html=True)


def tr(value: str) -> str:
    return ARABIC.get(value, value) if lang == "ar" else value


df = load_data()
test_df, effects = load_model()

st.title(t["title"])
st.markdown(t["subtitle"])
st.warning(t["notice"])

st.sidebar.subheader(t["filters"])
cities = st.sidebar.multiselect(
    t["city"], data.CITIES, format_func=tr, placeholder=t["all"]
)
specialties = st.sidebar.multiselect(
    t["specialty"], list(data.SPECIALTY_EFFECT), format_func=tr, placeholder=t["all"]
)


def apply_filters(frame: pd.DataFrame) -> pd.DataFrame:
    if cities:
        frame = frame[frame["city"].isin(cities)]
    if specialties:
        frame = frame[frame["specialty"].isin(specialties)]
    return frame


overview, priority, performance, about = st.tabs(t["tabs"])

with overview:
    view = apply_filters(df)
    if view.empty:
        st.info(t["empty"])
    else:
        ramadan = view.loc[view["is_ramadan"] == 1, "no_show"]
        cols = st.columns(4)
        cols[0].metric(t["appointments"], f"{len(view):,}")
        cols[1].metric(t["missed"], f"{view['no_show'].sum():,}")
        cols[2].metric(t["rate"], f"{view['no_show'].mean():.1%}")
        cols[3].metric(
            t["ramadan_rate"], f"{ramadan.mean():.1%}" if len(ramadan) else "-"
        )

        charts = view.assign(
            month=view["date"].dt.strftime("%m"),
            weekday=view["weekday"].map(tr),
            lead=pd.cut(
                view["lead_days"],
                [-1, 2, 7, 14, 30, 90],
                labels=["0-2", "3-7", "8-14", "15-30", "31-90"],
            ),
        )
        st.subheader(t["calendar"])
        st.caption(t["calendar_help"])
        st.altair_chart(calendar_chart(view), width="stretch")
        st.subheader(t["by_month"])
        months = [f"{m:02d}" for m in range(1, 13)]
        st.altair_chart(rate_chart(charts, "month", t["month"], months), width="stretch")
        left, right = st.columns(2)
        with left:
            st.subheader(t["by_day"])
            st.altair_chart(
                rate_chart(charts, "weekday", t["weekday"], [tr(d) for d in WEEKDAYS]),
                width="stretch",
            )
        with right:
            st.subheader(t["by_lead"])
            order = ["0-2", "3-7", "8-14", "15-30", "31-90"]
            st.altair_chart(rate_chart(charts, "lead", t["lead"], order), width="stretch")

with priority:
    st.caption(t["priority_help"])
    view = apply_filters(test_df)
    if view.empty:
        st.info(t["empty"])
    else:
        left, right = st.columns(2)
        day = left.selectbox(
            t["pick_day"],
            sorted(view["date"].unique()),
            format_func=lambda d: f"{tr(pd.Timestamp(d).day_name())} {pd.Timestamp(d):%Y-%m-%d}",
        )
        limit = right.number_input(t["capacity"], min_value=1, max_value=100, value=10)
        top = view[view["date"] == day].nlargest(int(limit), "risk")

        def reasons(row) -> str:
            strongest = effects.loc[row.name].nlargest(2)
            names = [REASONS[k][lang == "en"] for k, v in strongest.items() if v > 0.1]
            return ("، " if lang == "ar" else ", ").join(names) or t["no_reason"]

        table = pd.DataFrame(
            {
                t["time"]: top["hour"].map("{:02d}:00".format),
                t["patient"]: top["patient_id"],
                t["specialty"]: top["specialty"].map(tr),
                t["risk"]: (top["risk"] * 100).round(1),
                t["reasons"]: [reasons(row) for _, row in top.iterrows()],
            }
        )
        st.dataframe(
            table[table.columns[::-1]] if lang == "ar" else table,
            hide_index=True,
            width="stretch",
            column_config={
                t["risk"]: st.column_config.ProgressColumn(
                    format="%.0f%%", min_value=0, max_value=100
                )
            },
        )
        st.download_button(
            t["download"],
            table.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"reminders-{pd.Timestamp(day):%Y-%m-%d}.csv",
            mime="text/csv",
        )

with performance:
    y, p = test_df["no_show"], test_df["risk"]
    st.caption(
        t["all_data"].format(
            start=f"{test_df['date'].min():%Y-%m-%d}", end=f"{test_df['date'].max():%Y-%m-%d}"
        )
    )
    share = st.slider(t["contact_share"], 5, 50, 20, step=5, format="%d%%") / 100
    result = ml.capacity_metrics(y, p, share)
    cols = st.columns(4)
    cols[0].metric(t["precision"], f"{result['precision']:.1%}")
    cols[1].metric(t["recall"], f"{result['recall']:.1%}")
    cols[2].metric(t["auc"], f"{roc_auc_score(y, p):.3f}")
    cols[3].metric(t["ap"], f"{average_precision_score(y, p):.3f}")
    st.write(
        t["capacity_result"].format(
            contacted=result["contacted"],
            caught=result["caught"],
            total=int(y.sum()),
            random=round(y.sum() * share),
        )
    )

    st.subheader(t["calibration"])
    st.caption(t["calibration_help"])
    bins = (
        test_df.assign(bin=pd.qcut(p, 10, duplicates="drop"))
        .groupby("bin", observed=True)
        .agg(predicted=("risk", "mean"), actual=("no_show", "mean"))
        .reset_index(drop=True)
    )
    top_value = float(bins.max().max()) * 1.1
    scale = alt.Scale(domain=[0, top_value])
    line = (
        alt.Chart(pd.DataFrame({"x": [0, top_value], "y": [0, top_value]}))
        .mark_line(strokeDash=[5, 5], color="gray")
        .encode(x=alt.X("x:Q", scale=scale), y=alt.Y("y:Q", scale=scale))
    )
    points = (
        alt.Chart(bins)
        .mark_circle(size=90, color=BLUE)
        .encode(
            x=alt.X("predicted:Q", title=t["predicted"], scale=scale, axis=alt.Axis(format="%")),
            y=alt.Y("actual:Q", title=t["actual"], scale=scale, axis=alt.Axis(format="%")),
            tooltip=[
                alt.Tooltip("predicted:Q", title=t["predicted"], format=".1%"),
                alt.Tooltip("actual:Q", title=t["actual"], format=".1%"),
            ],
        )
    )
    st.altair_chart((points + line).properties(height=340), width="stretch")

with about:
    st.markdown(t["about"])
