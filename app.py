import os
import json
from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv
from openai import APIError, OpenAI


load_dotenv()

st.set_page_config(page_title="地球接近天体")
st.title("地球接近天体")


@st.cache_data(ttl=3600)
def get_near_earth_objects(api_key: str, start_date: str, end_date: str) -> list[dict]:
    """NASA NeoWsから指定期間に地球へ接近する天体を取得する。"""
    response = requests.get(
        "https://api.nasa.gov/neo/rest/v1/feed",
        params={
            "start_date": start_date,
            "end_date": end_date,
            "api_key": api_key,
        },
        timeout=20,
    )
    response.raise_for_status()
    near_earth_objects = response.json()["near_earth_objects"]

    rows = []
    for approach_date, objects in near_earth_objects.items():
        for asteroid in objects:
            approach = asteroid["close_approach_data"][0]
            diameter = asteroid["estimated_diameter"]["meters"]
            rows.append(
                {
                    "接近日": approach_date,
                    "最接近時刻": approach["close_approach_date_full"],
                    "天体名": asteroid["name"],
                    "天体ID": asteroid["id"],
                    "推定最小直径 (m)": round(diameter["estimated_diameter_min"], 1),
                    "推定最大直径 (m)": round(diameter["estimated_diameter_max"], 1),
                    "最接近距離 (km)": round(
                        float(approach["miss_distance"]["kilometers"])
                    ),
                    "相対速度 (km/h)": round(
                        float(approach["relative_velocity"]["kilometers_per_hour"])
                    ),
                    "潜在的に危険": "はい"
                    if asteroid["is_potentially_hazardous_asteroid"]
                    else "いいえ",
                }
            )
    return rows


@st.cache_data(ttl=3600)
def get_hourly_distance_data(
    horizons_id: str, closest_approach_time: str
) -> pd.DataFrame:
    """JPL Horizonsから、最接近の前後24時間の地球との距離を毎時取得する。"""
    closest_time = pd.to_datetime(closest_approach_time)
    start_time = closest_time - pd.Timedelta(hours=24)
    stop_time = closest_time + pd.Timedelta(hours=24)

    response = requests.get(
        "https://ssd.jpl.nasa.gov/api/horizons.api",
        params={
            "format": "json",
            # NeoWsのIDはSPK IDなので、HorizonsのDES形式で指定する。
            "COMMAND": f"'DES= {horizons_id};'",
            "OBJ_DATA": "NO",
            "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "OBSERVER",
            "CENTER": "'500@399'",  # 地球中心
            "START_TIME": f"'{start_time:%Y-%m-%dT%H:%M}'",
            "STOP_TIME": f"'{stop_time:%Y-%m-%dT%H:%M}'",
            "STEP_SIZE": "'1h'",
            "QUANTITIES": "'20'",  # 地球からの距離と距離変化率
            "RANGE_UNITS": "KM",
            "CSV_FORMAT": "YES",
        },
        timeout=30,
    )
    response.raise_for_status()
    result = response.json().get("result", "")

    if "$$SOE" not in result or "$$EOE" not in result:
        raise ValueError("Horizonsから距離の時系列データを取得できませんでした。")

    data_section = result.split("$$SOE", maxsplit=1)[1].split("$$EOE", maxsplit=1)[0]
    rows = []
    for line in data_section.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) < 4 or not values[0]:
            continue
        rows.append(
            {
                "時刻": pd.to_datetime(values[0], format="%Y-%b-%d %H:%M"),
                "地球からの距離 (km)": float(values[3]),
            }
        )

    if not rows:
        raise ValueError("Horizonsの応答に有効な距離データがありません。")
    return pd.DataFrame(rows)


def analyze_threats(asteroids: list[dict], api_key: str) -> str:
    """表示中のNASAデータをOpenAIへ送り、一般向けの安全な要約を生成する。"""
    analysis_data = [
        {
            "name": asteroid["天体名"],
            "close_approach_time_utc": asteroid["最接近時刻"],
            "closest_distance_km": asteroid["最接近距離 (km)"],
            "relative_velocity_kmh": asteroid["相対速度 (km/h)"],
            "estimated_diameter_m": (
                f"{asteroid['推定最小直径 (m)']}〜{asteroid['推定最大直径 (m)']}"
            ),
            "potentially_hazardous_asteroid": asteroid["潜在的に危険"],
        }
        for asteroid in asteroids
    ]

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model="gpt-5.6-luna",
        store=False,
        instructions=(
            "あなたはNASAの地球接近天体データを説明する科学コミュニケーターです。"
            "渡されたデータだけを根拠に、日本語で簡潔に分析してください。"
            "最初に、データから言える結論を明確に述べてください。"
            "NASAの『潜在的に危険』フラグは、衝突予測ではないことを必ず説明してください。"
            "最も近づく天体の名称、時刻、距離を挙げ、"
            "公式の衝突リスク評価はNASA/JPL CNEOSを確認するよう案内してください。"
            "不明なことを推測したり、恐怖をあおる表現を使ったりしないでください。"
        ),
        input=(
            "今後3日間に地球へ接近する天体のNASA NeoWsデータです。\n"
            f"{json.dumps(analysis_data, ensure_ascii=False)}"
        ),
    )
    return response.output_text


api_key = os.getenv("NASA_API_KEY")
openai_api_key = os.getenv("OPEN_API_KEY") or os.getenv("OPENAI_API_KEY")
today = date.today()
end_day = today + timedelta(days=2)

st.caption(f"対象期間: {today:%Y-%m-%d} 〜 {end_day:%Y-%m-%d}")

if not api_key:
    st.error("NASA_API_KEY が設定されていません。.env ファイルを確認してください。")
    st.stop()

try:
    rows = get_near_earth_objects(api_key, today.isoformat(), end_day.isoformat())
except requests.RequestException as error:
    st.error("NASA NeoWsからデータを取得できませんでした。")
    st.info(
        "詳細: "
        f"{type(error).__name__}。"
        "APIキー、ネットワーク接続、NASA APIの利用状況を確認してください。"
    )
    st.stop()

if not rows:
    st.info("この期間に該当する天体はありません。")
else:
    dataframe = pd.DataFrame(rows).sort_values(["接近日", "最接近距離 (km)"])

    st.subheader("接近天体の一覧")
    header = st.columns([2.4, 1.5, 1.2, 1.4, 1.2, 1.2])
    for column, label in zip(
        header,
        [
            "天体名",
            "最接近時刻",
            "最接近距離 (km)",
            "相対速度 (km/h)",
            "推定直径 (m)",
            "危険性",
        ],
    ):
        column.caption(label)

    for asteroid in dataframe.to_dict("records"):
        columns = st.columns([2.4, 1.5, 1.2, 1.4, 1.2, 1.2])
        if columns[0].button(asteroid["天体名"], key=f"asteroid-{asteroid['天体ID']}"):
            st.session_state["selected_asteroid_id"] = asteroid["天体ID"]
        columns[1].write(asteroid["最接近時刻"])
        columns[2].write(f"{asteroid['最接近距離 (km)']:,}")
        columns[3].write(f"{asteroid['相対速度 (km/h)']:,}")
        columns[4].write(
            f"{asteroid['推定最小直径 (m)']}〜{asteroid['推定最大直径 (m)']}"
        )
        columns[5].write(asteroid["潜在的に危険"])

    st.divider()
    if st.button("AIで分析する", type="primary"):
        if not openai_api_key:
            st.error("OPEN_API_KEY が設定されていません。.env ファイルを確認してください。")
        else:
            try:
                with st.spinner("OpenAIが接近天体データを分析しています..."):
                    analysis = analyze_threats(dataframe.to_dict("records"), openai_api_key)
            except APIError as error:
                st.error("OpenAIによる分析を取得できませんでした。")
                st.info(f"詳細: {type(error).__name__}。APIキーと利用状況を確認してください。")
            else:
                st.subheader("AIによる分析")
                st.markdown(analysis)
                st.caption("これは提供データに基づくAIの説明であり、公式の衝突リスク評価ではありません。")

    selected_id = st.session_state.get("selected_asteroid_id")
    if selected_id:
        selected = dataframe.loc[dataframe["天体ID"] == selected_id].iloc[0]

        st.subheader(f"{selected['天体名']} の接近距離プロット")
        st.caption(
            "NASA/JPL Horizonsから、最接近時刻の前後24時間を1時間刻みで取得しています。"
        )
        try:
            with st.spinner("JPL Horizonsから毎時の距離データを取得しています..."):
                distance_data = get_hourly_distance_data(
                    selected["天体ID"], selected["最接近時刻"]
                )
        except (requests.RequestException, ValueError) as error:
            st.error("JPL Horizonsから距離の時系列データを取得できませんでした。")
            st.info(f"詳細: {type(error).__name__}。しばらくしてから再度お試しください。")
        else:
            minimum = distance_data.loc[distance_data["地球からの距離 (km)"].idxmin()]
            figure = go.Figure()
            figure.add_trace(
                go.Scatter(
                    x=distance_data["時刻"],
                    y=distance_data["地球からの距離 (km)"],
                    mode="lines+markers",
                    line={"color": "tomato", "width": 3},
                    marker={"size": 5},
                    hovertemplate=(
                        "時刻: %{x|%Y-%m-%d %H:%M}<br>"
                        "地球からの距離: %{y:,.0f} km<extra></extra>"
                    ),
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=[minimum["時刻"]],
                    y=[minimum["地球からの距離 (km)"]],
                    mode="markers+text",
                    marker={"size": 13, "color": "royalblue"},
                    text=[f"最接近: {minimum['地球からの距離 (km)']:,.0f} km"],
                    textposition="top center",
                    hoverinfo="skip",
                )
            )
            figure.update_layout(
                xaxis_title="時刻 (UTC)",
                yaxis_title="地球からの距離 (km)",
                showlegend=False,
                height=450,
                margin={"l": 20, "r": 20, "t": 20, "b": 20},
            )
            st.plotly_chart(figure, use_container_width=True)
