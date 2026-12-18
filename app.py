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
# 1. 페이지 기본 설정
# ---------------------------------------------------------
st.set_page_config(
    page_title="PropValue AI | 부동산 AI 가치평가 플랫폼",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# 2. 비밀번호 인증 (과제 요구사항: "kmis")
# ---------------------------------------------------------
def check_password() -> bool:
    if st.session_state.get("authenticated", False):
        return True

    st.markdown(
        """
        <div style='max-width:420px; margin:60px auto 20px auto; text-align:center;'>
            <h1>🏠 PropValue AI</h1>
            <p style='color:gray;'>AI 기반 부동산 적정가치 평가 & 투자 의사결정 시스템</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1.4, 1])
    with col2:
        with st.form("login_form"):
            pw = st.text_input("접속 비밀번호를 입력하세요", type="password", placeholder="비밀번호 입력")
            submitted = st.form_submit_button("로그인", use_container_width=True, type="primary")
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
# 3. 데이터 로드 & 전처리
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
    "waterfront": "수변(워터프론트) 조망",
    "view": "전망 등급",
    "condition": "건물 관리상태",
    "grade": "건축 품질등급",
    "house_age": "건물 연식",
    "is_renovated": "리모델링 여부",
    "lat": "위도(입지 남북)",
    "long": "경도(입지 동서)",
    "sqft_living15": "인근 15채 평균면적",
    "living_ratio": "주변 대비 면적비율",
}


def preprocess_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    # 이상치 제거 (예: 침실 33개 오기입 데이터 등)
    df = df[(df["bedrooms"] <= 10) & (df["price"] > 0) & (df["sqft_living"] > 0)].copy()
    df["house_age"] = np.maximum(0, 2015 - df["yr_built"])
    df["is_renovated"] = (df["yr_renovated"] > 0).astype(int)
    df["living_ratio"] = df["sqft_living"] / (df["sqft_living15"] + 1.0)
    df["pyeong"] = df["sqft_living"] / 35.5832
    return df.dropna(subset=FEATURE_COLS + ["price"]).reset_index(drop=True)


@st.cache_data(show_spinner="데이터를 불러오는 중입니다...")
def load_local_data(filepath: str) -> pd.DataFrame:
    raw = pd.read_csv(filepath)
    return preprocess_df(raw)


def format_money(usd: float, fx_rate: int, show_krw: bool) -> str:
    if show_krw:
        krw_eok = (usd * fx_rate) / 1e8
        return f"${usd:,.0f} (약 {krw_eok:.2f}억 원)"
    return f"${usd:,.0f}"


def format_delta_usd(val: float) -> str:
    if abs(val) < 0.5:
        return "$0"
    return f"${val:+,.0f}"


# ---------------------------------------------------------
# 4. AI 가치평가 모델 학습 (RandomForest + 예측 신뢰구간)
# ---------------------------------------------------------
@st.cache_resource(show_spinner="AI 가치평가 모델을 학습하는 중입니다...")
def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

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

    # 전체 매물에 대한 AI 적정가 산출 (저평가 매물 발굴용)
    df_scored = df.copy()
    df_scored["ai_fair_value"] = model.predict(X)
    df_scored["discount_pct"] = (
        (df_scored["ai_fair_value"] - df_scored["price"]) / df_scored["ai_fair_value"] * 100
    )

    # 테스트셋 샘플 저장 (성능 차트용)
    eval_df = pd.DataFrame({"actual": y_test.values, "predicted": y_pred_test})
    return model, metrics, df_scored, eval_df


def predict_with_interval(model: RandomForestRegressor, X_row: pd.DataFrame):
    """각 결정트리의 예측 분포를 이용해 90% 신뢰구간 산출"""
    tree_preds = np.array([tree.predict(X_row.values)[0] for tree in model.estimators_])
    mean_pred = float(np.mean(tree_preds))
    low_pred = float(np.percentile(tree_preds, 5))
    high_pred = float(np.percentile(tree_preds, 95))
    return mean_pred, low_pred, high_pred


def explain_local_waterfall(
    model: RandomForestRegressor, base_row: pd.Series, user_row: pd.Series
):
    """
    기준 주택(시장 중앙값) 대비 입력 매물의 가격 차이를
    5개 핵심 비즈니스 요인별 기여도로 분해 (순차 치환 방식 -> 합계 100% 일치)
    """
    groups = [
        ("입지<br>(위경도·시세)", ["lat", "long", "sqft_living15"]),
        ("면적·<br>구조", ["sqft_living", "sqft_lot", "bedrooms", "bathrooms", "floors", "living_ratio"]),
        ("품질·<br>상태", ["grade", "condition"]),
        ("조망·<br>수변", ["waterfront", "view"]),
        ("연식·<br>리모델링", ["house_age", "is_renovated"]),
    ]

    cur = base_row.copy()
    base_price = float(model.predict(pd.DataFrame([cur])[FEATURE_COLS])[0])
    prev_price = base_price

    names = ["시장<br>기준가"]
    values = [base_price]
    measures = ["absolute"]

    for group_name, cols in groups:
        for c in cols:
            cur[c] = user_row[c]
        new_price = float(model.predict(pd.DataFrame([cur])[FEATURE_COLS])[0])
        names.append(group_name)
        values.append(new_price - prev_price)
        measures.append("relative")
        prev_price = new_price

    names.append("AI 최종<br>적정가")
    values.append(prev_price)
    measures.append("total")
    return names, values, measures


# ---------------------------------------------------------
# 5. 사이드바: 데이터 연동 & 공통 설정
# ---------------------------------------------------------
with st.sidebar:
    st.title("🏠 PropValue AI")
    st.caption("AI Business Challenge 2027")
    st.divider()

    st.subheader("1. 데이터 소스")
    uploaded_file = st.file_uploader(
        "Kaggle 데이터셋 업로드 (kc_house_data.csv)",
        type=["csv"],
        help="같은 폴더에 kc_house_data.csv가 있으면 자동 로드됩니다.",
    )

    df = None
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        missing = [c for c in REQUIRED_COLS if c not in raw_df.columns]
        if missing:
            st.error(f"필수 컬럼 누락: {missing}")
            st.stop()
        df = preprocess_df(raw_df)
        st.success(f"업로드 데이터 로드 완료 ({len(df):,}건)")
    elif os.path.exists("kc_house_data.csv"):
        df = load_local_data("kc_house_data.csv")
        st.success(f"로컬 데이터 로드 완료 ({len(df):,}건)")
    else:
        st.warning(
            "`kc_house_data.csv` 파일이 없습니다.\n\n"
            "Kaggle(House Sales in King County, USA)에서 파일을 다운로드해 "
            "앱 폴더에 넣거나 위 업로더로 올려주세요."
        )
        st.stop()

    st.divider()
    st.subheader("2. 통화 표시 설정")
    show_krw = st.toggle("원화(억 원) 병기", value=True)
    fx_rate = st.number_input("적용 환율 (원/$)", min_value=1000, max_value=2000, value=1400, step=10)

    st.divider()
    if st.button("로그아웃", use_container_width=True):
        st.session_state["authenticated"] = False
        st.rerun()

# 모델 학습 실행
model, metrics, df_scored, eval_df = train_model(df)

# ---------------------------------------------------------
# 6. 상단 헤더 & KPI 요약
# ---------------------------------------------------------
st.title("🏠 PropValue AI — 부동산 AI 적정가치 평가 & 투자 플랫폼")
st.markdown(
    "부동산 시장의 **정보 비대칭**을 해소하기 위해 실거래 빅데이터 기반 **AI 가치평가, 설명 가능한 가격 요인 분석(XAI), "
    "저평가 급매물 발굴, 리모델링 ROI 및 금융 시뮬레이션**을 통합 제공합니다."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("학습 실거래 데이터", f"{len(df):,} 건")
k2.metric("AI 모델 설명력 (R²)", f"{metrics['r2']*100:.1f}%")
k3.metric("평균 절대 오차율 (MAPE)", f"{metrics['mape']:.1f}%")
k4.metric("발굴된 저평가 매물 (15%↑)", f"{(df_scored['discount_pct'] >= 15).sum():,} 건")

# ---------------------------------------------------------
# 7. 메인 4개 비즈니스 탭
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 AI 적정가 진단 & XAI",
    "🔨 리모델링 ROI · 금융 시뮬레이터",
    "🗺️ 저평가 급매물 레이더",
    "📊 시장 분석 & 모델 검증",
])

# =========================================================
# TAB 1: AI 적정가 진단 & 설명 가능한 AI (XAI)
# =========================================================
with tab1:
    st.subheader("매물 조건 입력 및 적정가치(Fair Value) 진단")

    zip_summary = (
        df.groupby("zipcode")[["lat", "long", "sqft_living15", "price"]]
        .median()
        .reset_index()
        .sort_values("price", ascending=False)
    )
    zip_options = zip_summary["zipcode"].tolist()

    c_in, c_out = st.columns([1.05, 1.45], gap="large")

    with c_in:
        st.markdown("##### 📋 매물 스펙 입력")
        selected_zip = st.selectbox(
            "지역 코드 (Zipcode, 시세 높은 순 정렬)",
            options=zip_options,
            index=len(zip_options) // 2,
            format_func=lambda z: f"Zipcode {z} (중위가 ${zip_summary.loc[zip_summary['zipcode']==z, 'price'].values[0]:,.0f})",
        )
        zip_row = zip_summary[zip_summary["zipcode"] == selected_zip].iloc[0]

        col_a, col_b = st.columns(2)
        with col_a:
            pyeong_in = st.slider("실내 전용면적 (평)", 15, 180, 58)
            sqft_living_in = int(pyeong_in * 35.5832)
            st.caption(f"≈ {sqft_living_in:,} sqft")

            bedrooms_in = st.slider("침실 수", 1, 8, 3)
            floors_in = st.select_slider("층수", options=[1.0, 1.5, 2.0, 2.5, 3.0], value=2.0)
            yr_built_in = st.slider("건축연도", 1900, 2015, 1995)

        with col_b:
            sqft_lot_in = st.slider("대지면적 (sqft)", 1000, 50000, 7500, step=500)
            bathrooms_in = st.select_slider(
                "욕실 수", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], value=2.5
            )
            grade_in = st.slider("건축 품질등급 (3-13, 평균 7-8)", 3, 13, 8)
            condition_in = st.slider("건물 관리상태 (1-5)", 1, 5, 3)

        col_c, col_d = st.columns(2)
        with col_c:
            view_in = st.slider("전망 등급 (0-4)", 0, 4, 0)
            waterfront_in = st.checkbox("수변(워터프론트) 조망 있음", value=False)
        with col_d:
            renovated_in = st.checkbox("리모델링 이력 있음", value=False)

        st.divider()
        asking_price = st.number_input(
            "매도 호가 입력 (USD) — 저평가/고평가 진단용",
            min_value=50000,
            max_value=5000000,
            value=int(zip_row["price"]),
            step=10000,
        )

    # 입력 벡터 생성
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

    # 세션에 저장해 Tab 2 시뮬레이터와 연동
    st.session_state["last_user_dict"] = user_dict
    st.session_state["last_pred_price"] = pred_price
    st.session_state["last_asking_price"] = asking_price

    gap_usd = pred_price - asking_price
    gap_pct = (gap_usd / pred_price) * 100

    if gap_pct >= 12:
        grade_badge, advice = "🟢 A등급 (강력 매수 검토 — 저평가)", "AI 적정가 대비 호가가 크게 낮아 안전마진이 충분합니다."
    elif gap_pct >= 3:
        grade_badge, advice = "🔵 B등급 (매수 적정 — 소폭 저평가)", "시장 적정가 대비 합리적인 가격대의 매물입니다."
    elif gap_pct >= -7:
        grade_badge, advice = "🟡 C등급 (적정 시세 — 협상 권장)", "적정 시세 수준입니다. 상태 점검 후 소폭 가격 협상을 권장합니다."
    else:
        grade_badge, advice = "🔴 D등급 (고평가 주의)", "유사 조건 실거래가 대비 호가가 높게 형성되어 있습니다."

    with c_out:
        st.markdown("##### 🤖 AI 가치평가 리포트")
        m1, m2 = st.columns(2)
        m1.metric(
            "AI 산출 적정 시장가치",
            format_money(pred_price, fx_rate, show_krw),
            delta=f"호가 대비 {gap_pct:+.1f}%",
        )
        m2.metric(
            "예측 90% 신뢰구간",
            f"${low_ci:,.0f} ~ ${high_ci:,.0f}",
            delta=f"호가: ${asking_price:,.0f}",
            delta_color="off",
        )

        st.info(f"**투자 매력도 판정: {grade_badge}**\n\n{advice}")

        # XAI 워터폴 차트 (시장 중앙값 매물 대비 요인별 기여도)
        base_row = df[FEATURE_COLS].median()
        w_names, w_vals, w_measures = explain_local_waterfall(model, base_row, pd.Series(user_dict))

        # 누적 최대값을 계산해 상단 라벨 잘림 방지
        cum_levels = [w_vals[0]]
        running = w_vals[0]
        for v, m in zip(w_vals[1:], w_measures[1:]):
            if m == "relative":
                running += v
                cum_levels.append(running)
            else:
                cum_levels.append(v)
        y_top = max(cum_levels) * 1.18

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=w_measures,
                x=w_names,
                y=w_vals,
                text=[
                    format_delta_usd(v) if m == "relative" else f"${v:,.0f}"
                    for v, m in zip(w_vals, w_measures)
                ],
                textposition="outside",
                cliponaxis=False,
                increasing={"marker": {"color": "#2E86AB"}},
                decreasing={"marker": {"color": "#E05A47"}},
                totals={"marker": {"color": "#1B3B6F"}},
            )
        )
        fig_wf.update_layout(
            title="🔍 설명 가능한 AI(XAI): 이 매물의 적정가 형성 요인 분해",
            yaxis_title="가격 (USD)",
            yaxis=dict(range=[0, y_top]),
            xaxis=dict(tickangle=0, tickfont=dict(size=11)),
            height=440,
            margin=dict(t=60, b=30, l=20, r=20),
            showlegend=False,
        )
        st.plotly_chart(fig_wf, use_container_width=True)


# =========================================================
# TAB 2: 리모델링 ROI & 금융(대출·수익률) 시뮬레이터
# =========================================================
with tab2:
    st.subheader("🔨 리모델링 가치 상승(ROI) & 금융 레버리지 시뮬레이터")
    st.caption("Tab 1에서 입력한 매물을 기준으로 리모델링 투자 수익성과 대출 상환·임대수익률을 동시에 분석합니다.")

    base_user = st.session_state["last_user_dict"].copy()
    base_pred = st.session_state["last_pred_price"]
    base_ask = st.session_state["last_asking_price"]

    sim_left, sim_right = st.columns(2, gap="large")

    # (좌) 리모델링 What-If 시뮬레이터
    with sim_left:
        st.markdown("#### 1) 리모델링 What-If 시뮬레이션")
        add_grade = st.slider("리모델링 후 건축 품질등급 상승 (+등급)", 0, 3, 1)
        add_cond = st.slider("리모델링 후 관리상태 개선 (+단계)", 0, 2, 1)
        add_bath = st.select_slider("욕실 추가 신설", options=[0.0, 0.5, 1.0, 1.5], value=0.5)
        reno_cost = st.number_input("예상 리모델링 공사비 (USD)", min_value=5000, max_value=500000, value=60000, step=5000)

        after_dict = base_user.copy()
        after_dict["grade"] = min(13, base_user["grade"] + add_grade)
        after_dict["condition"] = min(5, base_user["condition"] + add_cond)
        after_dict["bathrooms"] = base_user["bathrooms"] + add_bath
        after_dict["is_renovated"] = 1

        after_pred = float(model.predict(pd.DataFrame([after_dict])[FEATURE_COLS])[0])
        value_gain = after_pred - base_pred
        net_profit = value_gain - reno_cost
        roi_pct = (net_profit / reno_cost) * 100

        r1, r2, r3 = st.columns(3)
        r1.metric("리모델링 후 예측가", f"${after_pred:,.0f}")
        r2.metric("예상 가치 상승분", f"${value_gain:+,.0f}")
        r3.metric("순수익 / ROI", f"${net_profit:+,.0f}", delta=f"ROI {roi_pct:+.1f}%")

        reno_vals = [base_pred, after_pred, base_pred + reno_cost]
        fig_reno = go.Figure(
            data=[
                go.Bar(
                    x=["리모델링 전", "리모델링 후", "매입가+공사비"],
                    y=reno_vals,
                    marker_color=["#94A3B8", "#2563EB", "#F59E0B"],
                    text=[f"${v:,.0f}" for v in reno_vals],
                    textposition="outside",
                    cliponaxis=False,
                )
            ]
        )
        fig_reno.update_layout(
            title="리모델링 전·후 가치 및 총투입비용 비교",
            height=340,
            yaxis_title="USD",
            yaxis=dict(range=[0, max(reno_vals) * 1.18]),
            xaxis=dict(tickangle=0),
            showlegend=False,
        )
        st.plotly_chart(fig_reno, use_container_width=True)

    # (우) 디지털 금융 연계: 주담대 & 수익률 시뮬레이터
    with sim_right:
        st.markdown("#### 2) 주택담보대출 & 임대수익률(Cap Rate) 분석")
        purchase_price = st.number_input(
            "매입 예정가 (USD)", min_value=50000, max_value=5000000, value=int(base_ask), step=10000
        )
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            ltv = st.slider("LTV 대출비율 (%)", 0, 80, 60)
            interest_rate = st.slider("대출 연금리 (%)", 2.0, 9.0, 4.8, step=0.1)
        with f_col2:
            loan_years = st.select_slider("대출 만기 (년)", options=[10, 15, 20, 30], value=30)
            monthly_rent = st.number_input(
                "예상 월 임대료 (USD)",
                min_value=500,
                max_value=30000,
                value=int(purchase_price * 0.005),
                step=100,
            )

        loan_amount = purchase_price * (ltv / 100.0)
        equity = purchase_price - loan_amount
        monthly_rate = (interest_rate / 100.0) / 12.0
        n_months = loan_years * 12

        if loan_amount > 0 and monthly_rate > 0:
            monthly_payment = loan_amount * (
                monthly_rate * (1 + monthly_rate) ** n_months
            ) / ((1 + monthly_rate) ** n_months - 1)
        elif loan_amount > 0:
            monthly_payment = loan_amount / n_months
        else:
            monthly_payment = 0.0

        annual_noi = monthly_rent * 12 * 0.78  # 운영비·세금 22% 가정
        cap_rate = (annual_noi / purchase_price) * 100
        monthly_cashflow = (monthly_rent * 0.78) - monthly_payment
        coc_return = ((monthly_cashflow * 12) / equity * 100) if equity > 0 else 0.0

        fm1, fm2, fm3 = st.columns(3)
        fm1.metric("필요 자기자본", format_money(equity, fx_rate, False))
        fm2.metric("월 원리금 상환액", f"${monthly_payment:,.0f}/월")
        fm3.metric("순임대수익률 (Cap Rate)", f"{cap_rate:.2f}%", delta=f"CoC {coc_return:+.1f}%")

        fin_vals = [monthly_rent * 0.78, monthly_payment, monthly_cashflow]
        fig_fin = go.Figure(
            data=[
                go.Bar(
                    x=["월 순임대수입<br>(NOI)", "월 원리금<br>상환액", "월 순현금흐름<br>(Cash Flow)"],
                    y=fin_vals,
                    marker_color=["#10B981", "#EF4444", "#3B82F6" if monthly_cashflow >= 0 else "#DC2626"],
                    text=[f"${monthly_rent*0.78:,.0f}", f"${monthly_payment:,.0f}", f"${monthly_cashflow:+,.0f}"],
                    textposition="outside",
                    cliponaxis=False,
                )
            ]
        )
        y_min_fin = min(0, min(fin_vals) * 1.25)
        y_max_fin = max(fin_vals) * 1.22
        fig_fin.update_layout(
            title="월간 현금흐름(Cash Flow) 구조",
            height=340,
            yaxis_title="USD / 월",
            yaxis=dict(range=[y_min_fin, y_max_fin]),
            xaxis=dict(tickangle=0),
            showlegend=False,
        )
        st.plotly_chart(fig_fin, use_container_width=True)


# =========================================================
# TAB 3: 저평가 급매물 레이더 & 지도 탐색
# =========================================================
with tab3:
    st.subheader("🗺️ AI 저평가 매물 발굴 레이더")
    st.caption("전체 실거래 데이터 중 AI 적정가 대비 실제 가격이 크게 낮은 저평가 매물을 조건별로 필터링합니다.")

    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        max_budget = st.slider("최대 예산 (USD)", 200000, 2500000, 800000, step=50000)
    with fc2:
        min_discount = st.slider("최소 저평가율 (%)", 5, 40, 15)
    with fc3:
        min_grade = st.slider("최소 건축등급", 5, 12, 7)
    with fc4:
        only_waterfront = st.checkbox("워터프론트 매물만 보기", value=False)

    filtered = df_scored[
        (df_scored["price"] <= max_budget)
        & (df_scored["discount_pct"] >= min_discount)
        & (df_scored["grade"] >= min_grade)
    ].copy()
    if only_waterfront:
        filtered = filtered[filtered["waterfront"] == 1]

    filtered = filtered.sort_values("discount_pct", ascending=False)
    st.write(f"조건에 부합하는 저평가 매물: **{len(filtered):,}건**")

    if len(filtered) == 0:
        st.warning("조건에 맞는 매물이 없습니다. 예산이나 저평가율 기준을 완화해 보세요.")
    else:
        map_sample = filtered.head(400)
        fig_map = px.scatter_map(
            map_sample,
            lat="lat",
            lon="long",
            color="discount_pct",
            size="sqft_living",
            color_continuous_scale="Tealgrn",
            center={
                "lat": float(map_sample["lat"].mean()),
                "lon": float(map_sample["long"].mean()),
            },
            zoom=9.5,
            height=460,
            map_style="carto-positron",
            hover_data={
                "zipcode": True,
                "price": ":$,.0f",
                "ai_fair_value": ":$,.0f",
                "discount_pct": ":.1f",
                "grade": True,
                "bedrooms": True,
                "lat": False,
                "long": False,
            },
            labels={
                "discount_pct": "저평가율(%)",
                "price": "실거래가",
                "ai_fair_value": "AI 적정가",
                "grade": "건축등급",
            },
        )
        fig_map.update_layout(
            margin=dict(t=10, b=10, l=10, r=10),
        )
        st.plotly_chart(fig_map, use_container_width=True)

        st.markdown("##### 🏆 저평가 TOP 20 추천 매물 리스트")
        top20 = filtered.head(20)[
            ["zipcode", "price", "ai_fair_value", "discount_pct", "pyeong", "bedrooms", "bathrooms", "grade", "yr_built"]
        ].copy()
        top20.columns = [
            "지역코드", "실거래가($)", "AI 적정가($)", "저평가율(%)",
            "전용면적(평)", "침실", "욕실", "건축등급", "건축연도",
        ]
        st.dataframe(
            top20.style.format({
                "실거래가($)": "${:,.0f}",
                "AI 적정가($)": "${:,.0f}",
                "저평가율(%)": "{:.1f}%",
                "전용면적(평)": "{:.1f}평",
            }),
            use_container_width=True,
            hide_index=True,
        )


# =========================================================
# TAB 4: 시장 분석 & AI 모델 성능 검증
# =========================================================
with tab4:
    st.subheader("📊 AI 모델 신뢰도 검증 및 핵심 가격 결정 요인")

    v1, v2 = st.columns(2, gap="large")

    # 변수 중요도 (Global XAI)
    with v1:
        imp_df = pd.DataFrame({
            "변수": [FEATURE_LABELS[c] for c in FEATURE_COLS],
            "중요도": model.feature_importances_ * 100,
        }).sort_values("중요도", ascending=True)

        fig_imp = px.bar(
            imp_df,
            x="중요도",
            y="변수",
            orientation="h",
            title="전역 변수 중요도 (Feature Importance, %)",
            text=imp_df["중요도"].map(lambda x: f"{x:.1f}%"),
            color="중요도",
            color_continuous_scale="Blues",
        )
        fig_imp.update_traces(textposition="outside", cliponaxis=False)
        fig_imp.update_layout(
            height=460,
            showlegend=False,
            coloraxis_showscale=False,
            xaxis=dict(range=[0, imp_df["중요도"].max() * 1.18], tickangle=0),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # 실제가 vs 예측가 산점도
    with v2:
        sample_eval = eval_df.sample(min(1000, len(eval_df)), random_state=42)
        max_axis = float(np.percentile(sample_eval["actual"], 99))
        fig_sc = px.scatter(
            sample_eval,
            x="actual",
            y="predicted",
            opacity=0.5,
            title=f"테스트셋 예측 정확도 검증 (R² = {metrics['r2']:.3f}, MAE = ${metrics['mae']:,.0f})",
            labels={"actual": "실제 거래가 (USD)", "predicted": "AI 예측가 (USD)"},
        )
        fig_sc.add_shape(
            type="line", x0=0, y0=0, x1=max_axis, y1=max_axis,
            line=dict(color="red", dash="dash"),
        )
        fig_sc.update_xaxes(range=[0, max_axis], tickangle=0)
        fig_sc.update_yaxes(range=[0, max_axis])
        fig_sc.update_layout(height=460)
        st.plotly_chart(fig_sc, use_container_width=True)

    # 지역(Zipcode)별 중위 매매가 TOP 15 (가로 막대형으로 글자 겹침/기울어짐 방지)
    st.markdown("##### 🏙️ 지역(Zipcode)별 중위 매매가 TOP 15")
    top_zip = (
        df.groupby("zipcode", as_index=False)["price"]
        .median()
        .sort_values("price", ascending=False)
        .head(15)
        .sort_values("price", ascending=True)
    )
    top_zip["zipcode"] = top_zip["zipcode"].astype(str)
    fig_zip = px.bar(
        top_zip,
        x="price",
        y="zipcode",
        orientation="h",
        text=top_zip["price"].map(lambda x: f"${x/1e6:.2f}M"),
        labels={"zipcode": "지역 코드 (Zipcode)", "price": "중위 매매가 (USD)"},
        color="price",
        color_continuous_scale="Viridis",
    )
    fig_zip.update_traces(textposition="outside", cliponaxis=False)
    fig_zip.update_layout(
        height=460,
        coloraxis_showscale=False,
        xaxis=dict(range=[0, top_zip["price"].max() * 1.15], tickangle=0),
        yaxis=dict(type="category"),
    )
    st.plotly_chart(fig_zip, use_container_width=True)
