from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
# scipy가 설치되지 않은 환경에서도 앱 전체가 중단되지 않도록 선택적으로 사용
try:
    from scipy.stats import pearsonr, spearmanr
    SCIPY_AVAILABLE = True
except ImportError:
    pearsonr = spearmanr = None
    SCIPY_AVAILABLE = False

# --------------------------------------------------
# 기본 설정
# CSV 두 파일을 app.py와 같은 폴더에 두면 자동으로 읽습니다.
# --------------------------------------------------
st.set_page_config(
    page_title="섹스머신과 모은찬의 성관계 분석",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
CAR_FILE = BASE_DIR / "20251231_aligned.csv"
PM_FILE = BASE_DIR / "korea_monthly_pm10_201901_202512.csv"

st.title("자동차 사건 건수와 미세먼지(PM10) 상관관계 분석")
st.caption("2019년 1월~2025년 12월 월별 데이터를 자동으로 불러와 분석합니다.")


@st.cache_data
def read_csv_safely(path: Path) -> pd.DataFrame:
    """UTF-8 또는 CP949 인코딩 CSV 자동 읽기."""
    last_error = None
    for encoding in ("utf-8-sig", "cp949", "utf-8"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"CSV 인코딩을 확인할 수 없습니다: {last_error}")


# 파일 존재 여부 확인
missing_files = [p.name for p in (CAR_FILE, PM_FILE) if not p.exists()]
if missing_files:
    st.error(
        "분석에 필요한 CSV 파일을 찾을 수 없습니다.\n\n"
        "아래 파일을 app.py와 같은 폴더에 넣어 주세요:\n\n"
        + "\n".join(f"- {name}" for name in missing_files)
    )
    st.stop()

try:
    car_raw = read_csv_safely(CAR_FILE)
    pm_raw = read_csv_safely(PM_FILE)
except Exception as error:
    st.error(f"CSV 파일을 읽는 중 오류가 발생했습니다: {error}")
    st.stop()

# --------------------------------------------------
# 1. 원본 데이터
# --------------------------------------------------
st.header("1. 원본 데이터")

left, right = st.columns(2)
with left:
    st.subheader("자동차 사건 건수")
    st.dataframe(car_raw, use_container_width=True, hide_index=True)
with right:
    st.subheader("월별 미세먼지(PM10)")
    st.dataframe(pm_raw, use_container_width=True, hide_index=True)

# --------------------------------------------------
# 2. 데이터 전처리 및 월별 결합
# --------------------------------------------------
required_car = {"연도", *[f"{month}월" for month in range(1, 13)]}
required_pm = {"연도", "월", "미세먼지_PM10_ug_m3"}

if not required_car.issubset(car_raw.columns):
    st.error("자동차 데이터의 열 구성이 예상과 다릅니다. '연도'와 '1월'~'12월' 열이 필요합니다.")
    st.stop()
if not required_pm.issubset(pm_raw.columns):
    st.error("미세먼지 데이터에 '연도', '월', '미세먼지_PM10_ug_m3' 열이 필요합니다.")
    st.stop()

car = car_raw.melt(
    id_vars=["연도"],
    value_vars=[f"{month}월" for month in range(1, 13)],
    var_name="월",
    value_name="자동차 사건 건수",
)
car["연도"] = pd.to_numeric(car["연도"], errors="coerce")
car["월"] = car["월"].str.replace("월", "", regex=False)
car["월"] = pd.to_numeric(car["월"], errors="coerce")
car["자동차 사건 건수"] = pd.to_numeric(car["자동차 사건 건수"], errors="coerce")

pm = pm_raw[["연도", "월", "미세먼지_PM10_ug_m3"]].copy()
pm["연도"] = pd.to_numeric(pm["연도"], errors="coerce")
pm["월"] = pd.to_numeric(pm["월"], errors="coerce")
pm["미세먼지 농도(μg/m³)"] = pd.to_numeric(
    pm["미세먼지_PM10_ug_m3"], errors="coerce"
)
pm = pm[["연도", "월", "미세먼지 농도(μg/m³)"]]

data = pd.merge(car, pm, on=["연도", "월"], how="inner")
data = data.dropna(
    subset=["연도", "월", "자동차 사건 건수", "미세먼지 농도(μg/m³)"]
).sort_values(["연도", "월"])

data["기준월"] = pd.to_datetime(
    dict(
        year=data["연도"].astype(int),
        month=data["월"].astype(int),
        day=1,
    ),
    errors="coerce",
)
data["연월"] = data["기준월"].dt.strftime("%Y-%m")
data = data.dropna(subset=["기준월"]).reset_index(drop=True)

if data.empty:
    st.error("두 CSV 파일에서 서로 일치하는 월별 데이터를 찾지 못했습니다.")
    st.stop()

# --------------------------------------------------
# 3. 통합 데이터 및 기초 통계
# --------------------------------------------------
st.header("2. 통합 월별 데이터")
st.dataframe(
    data[["연월", "자동차 사건 건수", "미세먼지 농도(μg/m³)"]],
    use_container_width=True,
    hide_index=True,
)

st.download_button(
    "통합 데이터 CSV 다운로드",
    data=data[["연월", "자동차 사건 건수", "미세먼지 농도(μg/m³)"]]
    .to_csv(index=False)
    .encode("utf-8-sig"),
    file_name="자동차사건_PM10_통합데이터.csv",
    mime="text/csv",
)

st.header("3. 기초 통계")
m1, m2, m3, m4 = st.columns(4)
m1.metric("분석 데이터", f"{len(data)}개월")
m2.metric("평균 자동차 사건 건수", f"{data['자동차 사건 건수'].mean():,.1f}건")
m3.metric("평균 PM10 농도", f"{data['미세먼지 농도(μg/m³)'].mean():,.1f} μg/m³")
m4.metric("분석 기간", f"{data['연월'].iloc[0]} ~ {data['연월'].iloc[-1]}")

st.dataframe(
    data[["자동차 사건 건수", "미세먼지 농도(μg/m³)"]]
    .describe()
    .T,
    use_container_width=True,
)

# --------------------------------------------------
# 4. 월별 추이 차트
# --------------------------------------------------
st.header("4. 월별 추이")
trend = go.Figure()
trend.add_trace(
    go.Scatter(
        x=data["기준월"],
        y=data["자동차 사건 건수"],
        name="자동차 사건 건수",
        mode="lines+markers",
    )
)
trend.add_trace(
    go.Scatter(
        x=data["기준월"],
        y=data["미세먼지 농도(μg/m³)"],
        name="미세먼지 PM10",
        mode="lines+markers",
        yaxis="y2",
    )
)
trend.update_layout(
    title="자동차 사건 건수와 미세먼지 농도의 월별 변화",
    xaxis_title="연월",
    yaxis=dict(title="자동차 사건 건수"),
    yaxis2=dict(title="PM10 농도 (μg/m³)", overlaying="y", side="right"),
    hovermode="x unified",
    legend=dict(orientation="h", y=1.12),
)
st.plotly_chart(trend, use_container_width=True)

# --------------------------------------------------
# 5. 상관관계 분석
# --------------------------------------------------
st.header("5. 상관관계 분석")

# 결측치와 무한대 값을 제거한 뒤 분석합니다.
corr_data = data[["연월", "자동차 사건 건수", "미세먼지 농도(μg/m³)"]].copy()
corr_data["자동차 사건 건수"] = pd.to_numeric(
    corr_data["자동차 사건 건수"], errors="coerce"
)
corr_data["미세먼지 농도(μg/m³)"] = pd.to_numeric(
    corr_data["미세먼지 농도(μg/m³)"], errors="coerce"
)
corr_data = corr_data.replace([float("inf"), float("-inf")], pd.NA)
corr_data = corr_data.dropna(
    subset=["자동차 사건 건수", "미세먼지 농도(μg/m³)"]
).copy()

x = corr_data["자동차 사건 건수"].astype(float)
y = corr_data["미세먼지 농도(μg/m³)"].astype(float)

st.write(f"상관관계 분석에 사용된 유효 데이터: **{len(corr_data)}개월**")

if len(corr_data) < 3:
    st.warning("상관관계 분석에는 유효한 월별 데이터가 최소 3개 필요합니다.")
elif x.nunique() < 2 or y.nunique() < 2:
    st.warning(
        "자동차 사건 건수 또는 미세먼지 농도가 모두 같은 값입니다. "
        "값의 변화가 있어야 상관계수를 계산할 수 있습니다."
    )
else:
    try:
        # 상관계수는 pandas로 계산하므로 scipy가 없어도 계산 가능
        pearson_r = x.corr(y, method="pearson")
        spearman_r = x.corr(y, method="spearman")

        # p-value는 scipy가 있을 때만 계산
        pearson_p = spearman_p = None
        if SCIPY_AVAILABLE:
            pearson_r_scipy, pearson_p = pearsonr(x.to_numpy(), y.to_numpy())
            spearman_r_scipy, spearman_p = spearmanr(x.to_numpy(), y.to_numpy())
            # 동일한 자료에 대한 결과이므로 scipy 결과를 사용
            pearson_r = float(pearson_r_scipy)
            spearman_r = float(spearman_r_scipy)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("피어슨 상관계수", f"{pearson_r:.3f}")
        c2.metric("피어슨 p-value", f"{pearson_p:.4f}" if pearson_p is not None else "scipy 설치 필요")
        c3.metric("스피어만 상관계수", f"{spearman_r:.3f}")
        c4.metric("스피어만 p-value", f"{spearman_p:.4f}" if spearman_p is not None else "scipy 설치 필요")

        magnitude = abs(pearson_r)
        if magnitude < 0.2:
            strength = "매우 약한"
        elif magnitude < 0.4:
            strength = "약한"
        elif magnitude < 0.6:
            strength = "중간 정도의"
        elif magnitude < 0.8:
            strength = "강한"
        else:
            strength = "매우 강한"

        direction = "양(+)의" if pearson_r >= 0 else "음(-)의"
        st.write(
            f"**해석:** 피어슨 상관계수 기준으로 두 변수 사이에는 "
            f"{strength} {direction} 상관관계가 관찰됩니다."
        )
        if pearson_p is None:
            st.info("p-value까지 확인하려면 터미널에서 `pip install scipy`를 실행해 주세요.")
        elif pearson_p < 0.05:
            st.write(
                "피어슨 검정의 p-value가 0.05보다 작아 통계적으로 유의한 "
                "선형 상관관계로 나타났습니다."
            )
        else:
            st.write(
                "피어슨 검정의 p-value가 0.05 이상이므로 통계적으로 유의한 "
                "선형 상관관계라고 보기 어렵습니다."
            )

        # Plotly의 trendline='ols'는 statsmodels 설치 여부에 따라 오류가 날 수
        # 있으므로 numpy로 회귀선을 직접 계산해 외부 의존성을 제거합니다.
        scatter = px.scatter(
            corr_data,
            x="자동차 사건 건수",
            y="미세먼지 농도(μg/m³)",
            hover_name="연월",
            title="자동차 사건 건수와 PM10 농도의 산점도 및 회귀선",
        )
        slope, intercept = np.polyfit(x.to_numpy(), y.to_numpy(), 1)
        x_line = np.linspace(float(x.min()), float(x.max()), 100)
        y_line = slope * x_line + intercept
        scatter.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="선형 회귀선",
            )
        )
        st.plotly_chart(scatter, use_container_width=True)

        st.caption(
            "주의: 상관관계는 인과관계를 의미하지 않습니다. 피어슨은 선형 관계, "
            "스피어만은 순위 기반의 단조 관계를 측정합니다. 계절성, 기상, 교통량 등 "
            "다른 요인의 영향도 별도로 검토해야 합니다."
        )
    except Exception as error:
        st.error(f"상관관계 계산 중 문제가 발생했습니다: {error}")
        st.info(
            "CSV의 숫자 형식과 결측값을 확인해 주세요. 예를 들어 숫자에 쉼표나 "
            "문자 단위가 포함되어 있으면 숫자로 변환되지 않을 수 있습니다."
        )

# --------------------------------------------------
# 6. 연도별 비교
# --------------------------------------------------
st.header("6. 연도별 평균 비교")
yearly = (
    data.groupby("연도", as_index=False)
    .agg(
        평균_자동차_사건=("자동차 사건 건수", "mean"),
        평균_PM10=("미세먼지 농도(μg/m³)", "mean"),
    )
)
st.dataframe(yearly, use_container_width=True, hide_index=True)

year_chart = go.Figure()
year_chart.add_trace(
    go.Bar(
        x=yearly["연도"],
        y=yearly["평균_자동차_사건"],
        name="평균 자동차 사건 건수",
    )
)
year_chart.add_trace(
    go.Scatter(
        x=yearly["연도"],
        y=yearly["평균_PM10"],
        name="평균 PM10",
        mode="lines+markers",
        yaxis="y2",
    )
)
year_chart.update_layout(
    title="연도별 자동차 사건 건수와 PM10 평균",
    xaxis_title="연도",
    yaxis=dict(title="평균 자동차 사건 건수"),
    yaxis2=dict(title="평균 PM10 (μg/m³)", overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.12),
)
st.plotly_chart(year_chart, use_container_width=True)

st.success("분석이 완료되었습니다. CSV 파일은 자동으로 불러왔으며 별도 업로드가 필요하지 않습니다.")
