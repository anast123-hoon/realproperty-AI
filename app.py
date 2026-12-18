import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# 1. 페이지 설정
# ---------------------------------------------------------
st.set_page_config(
    page_title="PropValue AI",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PLOTLY_CFG = {"displayModeBar": False, "responsive": True}


# ---------------------------------------------------------
# 2. 모던 미니멀 디자인 CSS (핀테크·프롭테크 스타일)
# ---------------------------------------------------------
def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

        html, body, [class*="css"] {
            font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
            color: #0F172A;
        }

        .stApp {
            background-color: #F8FAFC;
        }

        .block-container {
            max-width: 1120px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }

        /* 카드 컨테이너 */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 16px !important;
            padding: 1.25rem 1.4rem !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* 상단 미니멀 브랜드 헤더 */
        .pv-topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 1.25rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .pv-brand {
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #0F172A;
            margin: 0;
        }
        .pv-brand span {
            color: #2563EB;
        }
        .pv-sub {
            font-size: 0.88rem;
            color: #64748B;
            margin-top: 2px;
        }
        .pv-badges {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .pv-pill {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 5px 12px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #334155;
        }
        .pv-pill b {
            color: #2563EB;
        }

        /* 세그먼트형 탭 디자인 */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #EFF3F8;
            padding: 5px;
            border-radius: 12px;
            border-bottom: none;
            margin-bottom: 1.2rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 40px;
            border-radius: 9px;
            padding: 0 16px;
            font-size: 0.9rem;
            font-weight: 600;
            color: #64748B;
            border: none !important;
            background-color: transparent;
        }
        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* 예측 결과 히어로 카드 */
        .pv-hero-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #64748B;
            letter-spacing: 0.02em;
        }
        .pv-hero-price {
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #0F172A;
            line-height: 1.2;
            margin: 6px 0 4px 0;
        }
        .pv-hero-sub {
            font-size: 0.9rem;
            color: #64748B;
            margin-bottom: 14px;
        }
        .pv-status {
            display: inline-block;
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 0.84rem;
            font-weight: 700;
            margin-bottom: 8px;
        }
        .pv-status-good { background: #ECFDF5; color: #047857; }
        .pv-status-mid  { background: #EFF6FF; color: #1D4ED8; }
        .pv-status-warn { background: #FEF2F2; color: #B91C1C; }

        .pv-section-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.25rem;
            letter-spacing: -0.02em;
        }
        .pv-section-desc {
            font-size: 0.84rem;
            color: #64748B;
            margin-bottom: 0.9rem;
        }

        /* Metric 숫자 정리 */
        [data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            color: #0F172A;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.8rem !important;
            color: #64748B !important;
            font-weight: 600 !important;
        }

        /* 라디오 버튼을 깔끔한 필(Pill) 토글로 */
        div[role="radiogroup"] {
            gap: 8px;
        }
        div[role="radiogroup"] label {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 6px 14px;
            font-weight: 600;
            font-size: 0.88rem;
        }

        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_css()


# ---------------------------------------------------------
# 3. 비밀번호 인증 ("kmis")
# ---------------------------------------------------------
def check_password() -> bool:
    if st.session_state.get("authenticated", False):
        return True

    st.markdown("<div style='height: 70px;'></div>", unsafe_allow_html=True)
    _, col_mid, _ = st.columns([1, 1.35, 1])
    with col_mid:
        with st.container(border=True):
            st.markdown(
                """
                <div style='text-align:center; padding: 8px 0 18px 0;'>
                    <div style='font-size:1.65rem; font-weight:800; letter-spacing:-0.03em; color:#0F172A;'>
                        PropValue <span style='color:#2563EB;'>AI</span>
                    </div>
                    <div style='font-size:0.88rem; color:#64748B; margin-top:4px;'>
                        데이터 기반 부동산 적정가치 평가 플랫폼
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.form("login_form"):
                pw = st.text_input("비밀번호", type="password", placeholder="접속 코드를 입력하세요")
                submitted = st.form_submit_button("시작하기", use_container_width=True, type="primary")
                if submitted:
                    if pw == "kmis":
                        st.session_state["authenticated"] = True
                        st.rerun()
                    else:
                        st.error("비밀번호가 올바르지 않습니다.")
    return False


if not check_password():
    st.stop()


# ---------------------------------------------------------
# 4. 데이터 로드 & 전처리
# ---------------------------------------------------------
REQUIRED_COLS = [
    "price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "grade", "sqft_above", "sqft_basement",
    "yr_built", "yr_renovated", "zipcode", "lat", "long", "sqft_living15", "sqft_lot15",
]

FEATURE_COLS = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "grade", "house_age",
    "is_renovated", "lat", "long", "sqft_living15", "living_ratio",
]

FEATURE_LABELS = {
    "bedrooms": "침실 수",
    "bathrooms": "욕실 수",
    "sqft_living": "실내 전용면적",
    "sqft_lot": "대지면적",
    "floors": "층수",
    "waterfront": "워터프론트 조망",
    "view": "전망 등급",
    "condition": "건물 관리상태",
    "grade": "건축 품질등급",
    "house_age": "건물 연식",
    "is_renovated": "리모델링 여부",
    "lat": "위도 (입지 남북)",
    "long": "경도 (입지 동서)",
    "sqft_living15": "인근 평균면적",
    "living_ratio": "주변 대비 면적비율",
}


def preprocess_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df = df[(df["bedrooms"] <= 10) & (df["price"] > 0) & (df["sqft_living"] > 0)].copy()
    df["house_age"] = np.maximum(0, 2015 - df["yr_built"])
    df["is_renovated"] = (df["yr_renovated"] > 0).astype(int)
    df["living_ratio"] = df["sqft_living"] / (df["sqft_living15"] + 1.0)
    df["pyeong"] = df["sqft_living"] / 35.5832
    return df.dropna(subset=FEATURE_COLS + ["price"]).reset_index(drop=True)


@st.cache_data(show_spinner="데이터를 불러오는 중입니다...")
def load_local_data(filepath: str) -> pd.DataFrame:
    return preprocess_df(pd.read_csv(filepath))


def format_krw_sub(usd: float, fx_rate: int) -> str:
    return f"약 {(usd * fx_rate) / 1e8:.2f}억 원"


def format_delta_usd(val: float) -> str:
    if abs(val) < 0.5:
        return "$0"
    return f"${val:+,.0f}"


# ---------------------------------------------------------
# 5. AI 가치평가 모델 & XAI · 유사매물 매칭
# ---------------------------------------------------------
@st.cache_resource(show_spinner="AI 모델을 준비하는 중입니다...")
def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(
        n_estimators=60,
        max_depth=15,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, y_pred_test),
        "mae": mean_absolute_error(y_test, y_pred_test),
        "mape": mean_absolute_percentage_error(y_test, y_pred_test) * 100,
    }

    df_scored = df.copy()
    df_scored["ai_fair_value"] = model.predict(X)
    df_scored["discount_pct"] = (
        (df_scored["ai_fair_value"] - df_scored["price"]) / df_scored["ai_fair_value"] * 100
    )
    eval_df = pd.DataFrame({"actual": y_test.values, "predicted": y_pred_test})
    return model, metrics, df_scored, eval_df


def predict_with_interval(model: RandomForestRegressor, X_row: pd.DataFrame):
    tree_preds = np.array([tree.predict(X_row.values)[0] for tree in model.estimators_])
    return (
        float(np.mean(tree_preds)),
        float(np.percentile(tree_preds, 5)),
        float(np.percentile(tree_preds, 95)),
    )


def explain_local_waterfall(model: RandomForestRegressor, base_row: pd.Series, user_row: pd.Series):
    groups = [
        ("입지", ["lat", "long", "sqft_living15"]),
        ("면적·구조", ["sqft_living", "sqft_lot", "bedrooms", "bathrooms", "floors", "living_ratio"]),
        ("품질·상태", ["grade", "condition"]),
        ("조망", ["waterfront", "view"]),
        ("연식", ["house_age", "is_renovated"]),
    ]
    cur = base_row.copy()
    base_price = float(model.predict(pd.DataFrame([cur])[FEATURE_COLS])[0])
    prev_price = base_price

    names, values, measures = ["시장 기준가"], [base_price], ["absolute"]
    for group_name, cols in groups:
        for c in cols:
            cur[c] = user_row[c]
        new_price = float(model.predict(pd.DataFrame([cur])[FEATURE_COLS])[0])
        names.append(group_name)
        values.append(new_price - prev_price)
        measures.append("relative")
        prev_price = new_price

    names.append("AI 적정가")
    values.append(prev_price)
    measures.append("total")
    return names, values, measures


def find_comparable_sales(df: pd.DataFrame, user_dict: dict, top_n: int = 3) -> pd.DataFrame:
    comp_cols = ["lat", "long", "sqft_living", "grade", "house_age", "bedrooms"]
    mat = df[comp_cols].values.astype(float)
    means = mat.mean(axis=0)
    stds = mat.std(axis=0) + 1e-9
    norm_mat = (mat - means) / stds

    target = np.array([user_dict[c] for c in comp_cols], dtype=float)
    weights = np.array([2.5, 2.5, 2.0, 2.0, 0.8, 0.5])
    dists = np.sqrt((((norm_mat - (target - means) / stds) ** 2) * weights).sum(axis=1))
    top_idx = np.argsort(dists)[:top_n]
    return df.iloc[top_idx].copy()


def build_report_html(selected_zip, user_dict, pred_price, low_ci, high_ci, asking_price, gap_pct, fx_rate):
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>PropValue AI 가치평가 리포트</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; color: #0F172A; max-width: 720px; margin: 40px auto; padding: 24px; }}
.box {{ border: 1px solid #E2E8F0; border-radius: 12px; padding: 20px; margin-bottom: 18px; }}
h1 {{ font-size: 22px; margin: 0 0 6px 0; }} .sub {{ color: #64748B; font-size: 14px; }}
.price {{ font-size: 28px; font-weight: 800; color: #2563EB; margin: 8px 0; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
td {{ padding: 8px 0; border-bottom: 1px solid #F1F5F9; font-size: 14px; }}
td:last-child {{ text-align: right; font-weight: 600; }}
</style></head><body>
<h1>PropValue AI 부동산 가치평가 리포트</h1>
<div class="sub">지역 코드 Zipcode {selected_zip} · 실거래 빅데이터 기반 AI 산출</div>
<div class="box" style="margin-top:20px;">
  <div class="sub">AI 적정 시장가치</div>
  <div class="price">${pred_price:,.0f} ({format_krw_sub(pred_price, fx_rate)})</div>
  <div class="sub">90% 신뢰구간: ${low_ci:,.0f} ~ ${high_ci:,.0f} | 매도 호가 대비 {gap_pct:+.1f}%</div>
</div>
<div class="box">
  <strong>입력 매물 주요 스펙</strong>
  <table>
    <tr><td>매도 호가</td><td>${asking_price:,.0f}</td></tr>
    <tr><td>실내 전용면적</td><td>{user_dict['sqft_living']/35.5832:.1f}평 ({user_dict['sqft_living']:,} sqft)</td></tr>
    <tr><td>침실 / 욕실</td><td>{user_dict['bedrooms']}개 / {user_dict['bathrooms']}개</td></tr>
    <tr><td>건축 품질등급 / 관리상태</td><td>{user_dict['grade']}등급 / {user_dict['condition']}단계</td></tr>
    <tr><td>건물 연식 / 리모델링</td><td>{user_dict['house_age']}년 / {'있음' if user_dict['is_renovated'] else '없음'}</td></tr>
  </table>
</div></body></html>"""


# ---------------------------------------------------------
# 6. 사이드바 (최소한의 환경 설정만 배치)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 설정")
    show_krw = st.toggle("원화(억 원) 함께 표시", value=True)
    fx_rate = st.number_input("환율 (원/$)", min_value=1000, max_value=2000, value=1400, step=10)

    st.divider()
    with st.expander("데이터 교체 (선택)"):
        uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"])

    df = None
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        missing = [c for c in REQUIRED_COLS if c not in raw_df.columns]
        if missing:
            st.error(f"필수 컬럼 누락: {missing}")
            st.stop()
        df = preprocess_df(raw_df)
    elif os.path.exists("kc_house_data.csv"):
        df = load_local_data("kc_house_data.csv")
    else:
        st.warning("kc_house_data.csv 파일을 업로드해 주세요.")
        st.stop()

    st.caption(f"연동 데이터: {len(df):,}건")
    if st.button("로그아웃", use_container_width=True):
        st.session_state["authenticated"] = False
        st.rerun()

model, metrics, df_scored, eval_df = train_model(df)


# ---------------------------------------------------------
# 7. 상단 미니멀 헤더
# ---------------------------------------------------------
st.markdown(
    f"""
    <div class="pv-topbar">
        <div>
            <div class="pv-brand">PropValue <span>AI</span></div>
            <div class="pv-sub">실거래 빅데이터 기반 부동산 적정가치 평가 & 투자 분석</div>
        </div>
        <div class="pv-badges">
            <span class="pv-pill">실거래 <b>{len(df):,}건</b></span>
            <span class="pv-pill">모델 정확도 R² <b>{metrics['r2']*100:.1f}%</b></span>
            <span class="pv-pill">오차율 <b>{metrics['mape']:.1f}%</b></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 8. 메인 4개 탭 (간결한 라벨)
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "적정가 진단",
    "투자 시뮬레이터",
    "저평가 지도",
    "모델 검증",
])


# =========================================================
# TAB 1: 적정가 진단 & XAI + 유사 실거래 사례
# =========================================================
with tab1:
    zip_summary = (
        df.groupby("zipcode")[["lat", "long", "sqft_living15", "price"]]
        .median()
        .reset_index()
        .sort_values("price", ascending=False)
    )
    zip_options = zip_summary["zipcode"].tolist()

    col_left, col_right = st.columns([1.0, 1.45], gap="large")

    # 왼쪽: 핵심 5개 입력만 바로 노출, 세부 스펙은 접기
    with col_left:
        with st.container(border=True):
            st.markdown('<div class="pv-section-title">매물 조건 입력</div>', unsafe_allow_html=True)
            st.markdown('<div class="pv-section-desc">핵심 조건만 입력하면 AI가 즉시 적정가를 계산합니다.</div>', unsafe_allow_html=True)

            selected_zip = st.selectbox(
                "지역 (Zipcode)",
                options=zip_options,
                index=len(zip_options) // 2,
                format_func=lambda z: f"{z}  (중위 시세 ${zip_summary.loc[zip_summary['zipcode']==z, 'price'].values[0]:,.0f})",
            )
            zip_row = zip_summary[zip_summary["zipcode"] == selected_zip].iloc[0]

            pyeong_in = st.slider("실내 전용면적 (평)", 15, 160, 58)
            sqft_living_in = int(pyeong_in * 35.5832)

            s1, s2 = st.columns(2)
            with s1:
                bedrooms_in = st.slider("침실 수", 1, 8, 3)
            with s2:
                bathrooms_in = st.select_slider(
                    "욕실 수", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5], value=2.5
                )

            grade_in = st.slider("건축 품질등급 (평균 7~8)", 4, 13, 8)

            asking_price = st.number_input(
                "매도 호가 (USD)",
                min_value=50000,
                max_value=5000000,
                value=int(zip_row["price"]),
                step=10000,
            )

            with st.expander("상세 조건 설정 (연식 · 조망 · 리모델링)"):
                d1, d2 = st.columns(2)
                with d1:
                    yr_built_in = st.slider("건축연도", 1900, 2015, 1995)
                    floors_in = st.select_slider("층수", options=[1.0, 1.5, 2.0, 2.5, 3.0], value=2.0)
                    view_in = st.slider("전망 등급 (0-4)", 0, 4, 0)
                with d2:
                    sqft_lot_in = st.slider("대지면적 (sqft)", 1000, 40000, 7500, step=500)
                    condition_in = st.slider("관리상태 (1-5)", 1, 5, 3)
                    waterfront_in = st.checkbox("워터프론트 조망", value=False)
                    renovated_in = st.checkbox("리모델링 이력", value=False)

    # 예측 계산
    user_dict = {
        "bedrooms": bedrooms_in,
        "bathrooms": bathrooms_in,
        "sqft_living": sqft_living_in,
        "sqft_lot": sqft_lot_in,
        "floors": floors_in,
        "waterfront": int(waterfront_in),
        "view": view_in,
        "condition": condition_in,
        "grade": grade_in,
        "house_age": max(0, 2015 - yr_built_in),
        "is_renovated": int(renovated_in),
        "lat": float(zip_row["lat"]),
        "long": float(zip_row["long"]),
        "sqft_living15": float(zip_row["sqft_living15"]),
        "living_ratio": sqft_living_in / (float(zip_row["sqft_living15"]) + 1.0),
    }
    user_df = pd.DataFrame([user_dict])[FEATURE_COLS]
    pred_price, low_ci, high_ci = predict_with_interval(model, user_df)

    st.session_state["last_user_dict"] = user_dict
    st.session_state["last_pred_price"] = pred_price
    st.session_state["last_asking_price"] = asking_price

    gap_pct = ((pred_price - asking_price) / pred_price) * 100
    if gap_pct >= 10:
        status_cls, status_txt = "pv-status-good", f"저평가 매물 · 호가 대비 {gap_pct:+.1f}% 유리"
        summary_msg = "유사 조건 실거래가 대비 호가가 낮아 매수 메리트가 높습니다."
    elif gap_pct >= -5:
        status_cls, status_txt = "pv-status-mid", f"적정 시세 · 호가 대비 {gap_pct:+.1f}%"
        summary_msg = "시장 적정가 범위 내에 형성된 합리적인 가격대입니다."
    else:
        status_cls, status_txt = "pv-status-warn", f"고평가 주의 · 호가 대비 {gap_pct:+.1f}%"
        summary_msg = "AI 적정가 대비 호가가 높습니다. 가격 협상을 권장합니다."

    # 오른쪽: 히어로 결과 카드 + XAI 차트
    with col_right:
        with st.container(border=True):
            krw_line = f"{format_krw_sub(pred_price, fx_rate)} · " if show_krw else ""
            st.markdown(
                f"""
                <div class="pv-hero-label">AI 산출 적정 시장가치</div>
                <div class="pv-hero-price">${pred_price:,.0f}</div>
                <div class="pv-hero-sub">{krw_line}90% 신뢰구간 ${low_ci:,.0f} ~ ${high_ci:,.0f}</div>
                <div class="pv-status {status_cls}">{status_txt}</div>
                <div style="font-size:0.86rem; color:#475569; margin-bottom:10px;">{summary_msg}</div>
                """,
                unsafe_allow_html=True,
            )

            # XAI 워터폴
            base_row = df[FEATURE_COLS].median()
            w_names, w_vals, w_measures = explain_local_waterfall(model, base_row, pd.Series(user_dict))
            cum = [w_vals[0]]
            run = w_vals[0]
            for v, m in zip(w_vals[1:], w_measures[1:]):
                run = run + v if m == "relative" else v
                cum.append(run)
            y_top = max(cum) * 1.22

            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=w_measures,
                    x=w_names,
                    y=w_vals,
                    text=[
                        format_delta_usd(v) if m == "relative" else f"${v/1e3:,.0f}k"
                        for v, m in zip(w_vals, w_measures)
                    ],
                    textposition="outside",
                    cliponaxis=False,
                    increasing={"marker": {"color": "#2563EB"}},
                    decreasing={"marker": {"color": "#EF4444"}},
                    totals={"marker": {"color": "#0F172A"}},
                    connector={"line": {"color": "#CBD5E1", "width": 1}},
                )
            )
            fig_wf.update_layout(
                title=dict(text="가격 형성 요인 분해 (XAI)", font=dict(size=14, color="#334155"), x=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(range=[0, y_top], showgrid=True, gridcolor="#F1F5F9", title="", tickprefix="$"),
                xaxis=dict(tickangle=0, tickfont=dict(size=11, color="#475569")),
                height=310,
                margin=dict(t=42, b=10, l=10, r=10),
                showlegend=False,
            )
            st.plotly_chart(fig_wf, use_container_width=True, config=PLOTLY_CFG)

            report_html = build_report_html(
                selected_zip, user_dict, pred_price, low_ci, high_ci, asking_price, gap_pct, fx_rate
            )
            st.download_button(
                "가치평가 요약 리포트 다운로드 (.html)",
                data=report_html,
                file_name=f"PropValue_Report_{selected_zip}.html",
                mime="text/html",
                use_container_width=True,
            )

    # 하단: 유사 실거래 사례 TOP 3 (거래사례비교법)
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="pv-section-title">유사 실거래 비교 사례 TOP 3</div>', unsafe_allow_html=True)
        st.markdown('<div class="pv-section-desc">입력한 매물과 입지·면적·건축등급이 가장 비슷한 실제 거래 데이터입니다.</div>', unsafe_allow_html=True)

        comps = find_comparable_sales(df, user_dict, top_n=3)
        c_cols = st.columns(3)
        for idx, (_, row) in enumerate(comps.iterrows()):
            with c_cols[idx]:
                diff_pct = ((row["price"] - pred_price) / pred_price) * 100
                st.metric(
                    label=f"사례 {idx+1} · Zip {int(row['zipcode'])} ({int(row['yr_built'])}년)",
                    value=f"${row['price']:,.0f}",
                    delta=f"{row['pyeong']:.0f}평 · {int(row['grade'])}등급 ({diff_pct:+.1f}%)",
                    delta_color="off",
                )


# =========================================================
# TAB 2: 투자 시뮬레이터 (하나씩 집중해서 보는 전환 구조)
# =========================================================
with tab2:
    base_user = st.session_state["last_user_dict"].copy()
    base_pred = st.session_state["last_pred_price"]
    base_ask = st.session_state["last_asking_price"]

    sim_mode = st.radio(
        "시뮬레이션 모드",
        ["리모델링 ROI 분석", "대출 · 임대수익률 분석"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if sim_mode == "리모델링 ROI 분석":
        c1, c2 = st.columns([1, 1.35], gap="large")
        with c1:
            with st.container(border=True):
                st.markdown('<div class="pv-section-title">리모델링 시나리오</div>', unsafe_allow_html=True)
                st.markdown('<div class="pv-section-desc">품질 개선에 따른 가치 상승폭과 공사비 대비 수익률을 계산합니다.</div>', unsafe_allow_html=True)
                add_grade = st.slider("건축 품질등급 상승 (+등급)", 0, 3, 1)
                add_cond = st.slider("관리상태 개선 (+단계)", 0, 2, 1)
                add_bath = st.select_slider("욕실 추가", options=[0.0, 0.5, 1.0, 1.5], value=0.5)
                reno_cost = st.number_input("예상 공사비 (USD)", 5000, 500000, 60000, step=5000)

        after_dict = base_user.copy()
        after_dict["grade"] = min(13, base_user["grade"] + add_grade)
        after_dict["condition"] = min(5, base_user["condition"] + add_cond)
        after_dict["bathrooms"] = base_user["bathrooms"] + add_bath
        after_dict["is_renovated"] = 1

        after_pred = float(model.predict(pd.DataFrame([after_dict])[FEATURE_COLS])[0])
        value_gain = after_pred - base_pred
        net_profit = value_gain - reno_cost
        roi_pct = (net_profit / reno_cost) * 100

        with c2:
            with st.container(border=True):
                m1, m2, m3 = st.columns(3)
                m1.metric("리모델링 후 예측가", f"${after_pred:,.0f}")
                m2.metric("가치 상승분", f"${value_gain:+,.0f}")
                m3.metric("순수익 (ROI)", f"${net_profit:+,.0f}", delta=f"{roi_pct:+.1f}%")

                reno_vals = [base_pred, after_pred, base_pred + reno_cost]
                fig_reno = go.Figure(
                    go.Bar(
                        x=["현재 가치", "리모델링 후", "매입+공사비"],
                        y=reno_vals,
                        marker_color=["#94A3B8", "#2563EB", "#CBD5E1"],
                        text=[f"${v:,.0f}" for v in reno_vals],
                        textposition="outside",
                        cliponaxis=False,
                        width=0.48,
                    )
                )
                fig_reno.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    yaxis=dict(range=[0, max(reno_vals) * 1.22], showgrid=True, gridcolor="#F1F5F9", tickprefix="$"),
                    xaxis=dict(tickangle=0),
                    margin=dict(t=24, b=10, l=10, r=10),
                    showlegend=False,
                )
                st.plotly_chart(fig_reno, use_container_width=True, config=PLOTLY_CFG)

    else:
        c1, c2 = st.columns([1, 1.35], gap="large")
        with c1:
            with st.container(border=True):
                st.markdown('<div class="pv-section-title">대출 · 임대 조건</div>', unsafe_allow_html=True)
                st.markdown('<div class="pv-section-desc">레버리지 활용 시 월 현금흐름과 순임대수익률(Cap Rate)을 분석합니다.</div>', unsafe_allow_html=True)
                purchase_price = st.number_input("매입 예정가 (USD)", 50000, 5000000, int(base_ask), step=10000)
                ltv = st.slider("LTV 대출비율 (%)", 0, 80, 60)
                interest_rate = st.slider("연 대출금리 (%)", 2.0, 9.0, 4.8, step=0.1)
                loan_years = st.select_slider("대출 만기 (년)", options=[10, 15, 20, 30], value=30)
                monthly_rent = st.number_input("예상 월 임대료 (USD)", 500, 30000, int(purchase_price * 0.005), step=100)

        loan_amount = purchase_price * (ltv / 100.0)
        equity = purchase_price - loan_amount
        m_rate = (interest_rate / 100.0) / 12.0
        n_months = loan_years * 12

        if loan_amount > 0 and m_rate > 0:
            monthly_pay = loan_amount * (m_rate * (1 + m_rate) ** n_months) / ((1 + m_rate) ** n_months - 1)
        elif loan_amount > 0:
            monthly_pay = loan_amount / n_months
        else:
            monthly_pay = 0.0

        monthly_noi = monthly_rent * 0.78
        cap_rate = (monthly_noi * 12 / purchase_price) * 100
        monthly_cf = monthly_noi - monthly_pay
        coc = ((monthly_cf * 12) / equity * 100) if equity > 0 else 0.0

        with c2:
            with st.container(border=True):
                fm1, fm2, fm3 = st.columns(3)
                fm1.metric("필요 자기자본", f"${equity:,.0f}")
                fm2.metric("월 원리금 상환", f"${monthly_pay:,.0f}")
                fm3.metric("Cap Rate", f"{cap_rate:.2f}%", delta=f"CoC {coc:+.1f}%")

                fin_vals = [monthly_noi, monthly_pay, monthly_cf]
                fig_fin = go.Figure(
                    go.Bar(
                        x=["월 순임대수입", "월 원리금 상환", "월 순현금흐름"],
                        y=fin_vals,
                        marker_color=["#10B981", "#94A3B8", "#2563EB" if monthly_cf >= 0 else "#EF4444"],
                        text=[f"${monthly_noi:,.0f}", f"${monthly_pay:,.0f}", f"${monthly_cf:+,.0f}"],
                        textposition="outside",
                        cliponaxis=False,
                        width=0.48,
                    )
                )
                fig_fin.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    yaxis=dict(
                        range=[min(0, min(fin_vals) * 1.28), max(fin_vals) * 1.24],
                        showgrid=True,
                        gridcolor="#F1F5F9",
                        tickprefix="$",
                    ),
                    xaxis=dict(tickangle=0),
                    margin=dict(t=24, b=10, l=10, r=10),
                    showlegend=False,
                )
                st.plotly_chart(fig_fin, use_container_width=True, config=PLOTLY_CFG)


# =========================================================
# TAB 3: 저평가 매물 지도 탐색
# =========================================================
with tab3:
    with st.container(border=True):
        st.markdown('<div class="pv-section-title">저평가 매물 필터</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)
        with f1:
            max_budget = st.slider("최대 예산 (USD)", 200000, 2500000, 800000, step=50000)
        with f2:
            min_discount = st.slider("최소 저평가율 (%)", 5, 40, 15)
        with f3:
            min_grade = st.slider("최소 건축등급", 5, 12, 7)

    filtered = df_scored[
        (df_scored["price"] <= max_budget)
        & (df_scored["discount_pct"] >= min_discount)
        & (df_scored["grade"] >= min_grade)
    ].sort_values("discount_pct", ascending=False)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<div class="pv-section-title">발굴된 저평가 매물 · {len(filtered):,}건</div>',
            unsafe_allow_html=True,
        )
        if len(filtered) == 0:
            st.info("조건에 부합하는 매물이 없습니다. 예산이나 저평가율 기준을 조정해 보세요.")
        else:
            map_sample = filtered.head(350)
            fig_map = px.scatter_map(
                map_sample,
                lat="lat",
                lon="long",
                color="discount_pct",
                size="sqft_living",
                color_continuous_scale="Blues",
                center={
                    "lat": float(map_sample["lat"].mean()),
                    "lon": float(map_sample["long"].mean()),
                },
                zoom=9.5,
                height=420,
                map_style="carto-positron",
                hover_data={
                    "zipcode": True,
                    "price": ":$,.0f",
                    "ai_fair_value": ":$,.0f",
                    "discount_pct": ":.1f",
                    "grade": True,
                    "lat": False,
                    "long": False,
                },
                labels={"discount_pct": "저평가율(%)", "price": "실거래가", "ai_fair_value": "AI 적정가"},
            )
            fig_map.update_layout(margin=dict(t=8, b=8, l=0, r=0))
            st.plotly_chart(fig_map, use_container_width=True, config=PLOTLY_CFG)

            top10 = filtered.head(10)[
                ["zipcode", "price", "ai_fair_value", "discount_pct", "pyeong", "grade", "yr_built"]
            ].copy()
            top10.columns = ["지역코드", "실거래가", "AI 적정가", "저평가율", "면적(평)", "등급", "건축연도"]
            st.dataframe(
                top10.style.format({
                    "실거래가": "${:,.0f}",
                    "AI 적정가": "${:,.0f}",
                    "저평가율": "{:.1f}%",
                    "면적(평)": "{:.1f}평",
                }),
                use_container_width=True,
                hide_index=True,
            )


# =========================================================
# TAB 4: AI 모델 신뢰도 검증
# =========================================================
with tab4:
    with st.container(border=True):
        st.markdown('<div class="pv-section-title">모델 성능 요약 (RandomForest 앙상블)</div>', unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("학습 데이터", f"{len(df):,}건")
        k2.metric("결정계수 (R²)", f"{metrics['r2']*100:.1f}%")
        k3.metric("평균 오차 (MAE)", f"${metrics['mae']:,.0f}")
        k4.metric("평균 오차율 (MAPE)", f"{metrics['mape']:.1f}%")

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    v1, v2 = st.columns(2, gap="large")

    with v1:
        with st.container(border=True):
            st.markdown('<div class="pv-section-title">핵심 가격 결정 요인 TOP 8</div>', unsafe_allow_html=True)
            imp_df = (
                pd.DataFrame({
                    "변수": [FEATURE_LABELS[c] for c in FEATURE_COLS],
                    "중요도": model.feature_importances_ * 100,
                })
                .sort_values("중요도", ascending=False)
                .head(8)
                .sort_values("중요도", ascending=True)
            )
            fig_imp = px.bar(
                imp_df,
                x="중요도",
                y="변수",
                orientation="h",
                text=imp_df["중요도"].map(lambda x: f"{x:.1f}%"),
                color_discrete_sequence=["#2563EB"],
            )
            fig_imp.update_traces(textposition="outside", cliponaxis=False)
            fig_imp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                margin=dict(t=12, b=10, l=10, r=42),
                xaxis=dict(range=[0, imp_df["중요도"].max() * 1.26], showgrid=True, gridcolor="#F1F5F9", title="기여도 (%)"),
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig_imp, use_container_width=True, config=PLOTLY_CFG)

    with v2:
        with st.container(border=True):
            st.markdown('<div class="pv-section-title">실거래가 vs AI 예측가 정확도</div>', unsafe_allow_html=True)
            sample_eval = eval_df.sample(min(800, len(eval_df)), random_state=42)
            max_axis = float(np.percentile(sample_eval["actual"], 99))
            fig_sc = px.scatter(
                sample_eval,
                x="actual",
                y="predicted",
                opacity=0.45,
                color_discrete_sequence=["#2563EB"],
                labels={"actual": "실거래가 (USD)", "predicted": "AI 예측가 (USD)"},
            )
            fig_sc.add_shape(
                type="line", x0=0, y0=0, x1=max_axis, y1=max_axis,
                line=dict(color="#EF4444", dash="dash", width=1.5),
            )
            fig_sc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
                margin=dict(t=12, b=10, l=10, r=16),
                xaxis=dict(range=[0, max_axis], showgrid=True, gridcolor="#F1F5F9"),
                yaxis=dict(range=[0, max_axis], showgrid=True, gridcolor="#F1F5F9"),
            )
            st.plotly_chart(fig_sc, use_container_width=True, config=PLOTLY_CFG)
