import datetime
import json
import os
import re
import html
import requests
import pandas as pd
import FinanceDataReader as fdr
from google import genai
from google.genai import types

# ---------------------------------------------------------
# 0. Gemini AI API 키 및 모델 설정 (GitHub Secrets / 환경변수 로드)
# ---------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# 뉴스·재무 맥락 해석력을 더 높이고 싶다면 상위 모델(예: gemini-2.5-flash 등)로 변경 가능
AI_MODEL = os.environ.get("AI_MODEL", "gemini-3.5-flash-lite")

# ---------------------------------------------------------
# 1. 공통 및 2-트랙 필터 설정값
# ---------------------------------------------------------
MIN_TRADING_VALUE = 10_000_000_000  # 최소 당일 거래대금 (100억 원)
LOOKBACK_DAYS = 210                 # 120일 이동평균선 계산을 위해 약 140거래일 확보

# [조건 1] 볼린저밴드 하단 눌림목 + 떨어지는 칼날 방지
C1_BB_TOLERANCE = 1.02              # 볼린저밴드 하단 +2% 이내
C1_MAX_RSI = 45                     # RSI 45 이하
C1_REQUIRE_BULLISH_CANDLE = True    # 당일 양봉 마감 (종가 >= 시가)
MIN_DAILY_CHANGE_PCT = -5.0         # 당일 등락률 -5% 이상 (폭락주 제외)

# [조건 2] RSI 과매도 + 스토캐스틱 골든크로스
C2_MAX_RSI = 38                     # RSI 38 이하 (골든크로스 동시 충족)

# 제외할 종목명 키워드 및 국내 주요 ETF 브랜드 패턴
EXCLUDE_NAME_PATTERNS = [
    r"스팩", r"SPAC", r"리츠", r"REIT", r"투자회사", r"선박투자",
    r"맥쿼리인프라", r"인프라투융자", r"부동산투자", r"ETN", r"ETF",
    r"^(KODEX|TIGER|ACE|RISE|KBSTAR|SOL|HANARO|PLUS|KOSEF|ARIRANG|KIWOOM|TIMEFOLIO|KoAct|1Q|WON|히어로즈|마이티|파워|TREX|VITA|BNK|UNICORN|에셋플러스|마이다스)",
]
EXCLUDE_REGEX = re.compile("|".join(EXCLUDE_NAME_PATTERNS), re.IGNORECASE)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


# ---------------------------------------------------------
# 2. 데이터 수집 함수 (KRX 미사용 / 네이버 금융 + FDR)
# ---------------------------------------------------------
def is_excluded_stock(ticker: str, name: str) -> bool:
    """티커(우선주) 및 종목명 기준 제외 대상 여부 확인"""
    if not ticker or not name or not isinstance(name, str):
        return True
    # 국내 보통주는 6자리 티커 끝자리가 '0' (우선주는 5, 7, 9, K, L, M 등)
    if not str(ticker).endswith("0"):
        return True
    return bool(EXCLUDE_REGEX.search(name))


def fetch_market_context() -> dict:
    """당일 코스피·코스닥 지수 흐름(시장 온도계)을 수집합니다."""
    context = {}
    for idx_code in ["KOSPI", "KOSDAQ"]:
        url = f"https://m.stock.naver.com/api/index/{idx_code}/basic"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                context[idx_code] = {
                    "close": str(data.get("closePrice", "N/A")),
                    "change_pct": str(data.get("fluctuationsRatio", "0")),
                    "compare": str(data.get("compareToPreviousClosePrice", "0")),
                }
            else:
                context[idx_code] = {"close": "N/A", "change_pct": "N/A", "compare": "N/A"}
        except Exception:
            context[idx_code] = {"close": "N/A", "change_pct": "N/A", "compare": "N/A"}
    return context


def fetch_naver_listing(market: str) -> pd.DataFrame:
    """네이버 금융 모바일 API에서 전 종목 시세·거래대금 목록을 가져옵니다."""
    rows = []
    page = 1
    page_size = 100

    while True:
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize={page_size}"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code != 200:
                break
            data = resp.json()
            stocks = data.get("stocks", [])
            if not stocks:
                break

            for s in stocks:
                raw_amount = s.get("accumulatedTradingValueRaw")
                if raw_amount is not None:
                    amount_krw = float(raw_amount)
                else:
                    txt = str(s.get("accumulatedTradingValue", "0")).replace(",", "")
                    num = re.sub(r"[^0-9.]", "", txt)
                    amount_krw = float(num) * 1_000_000 if num else 0.0

                raw_ratio = str(s.get("fluctuationsRatio", "0")).replace(",", "")
                try:
                    change_pct = float(raw_ratio)
                except ValueError:
                    change_pct = 0.0

                rows.append({
                    "Market": market,
                    "Code": s.get("itemCode", ""),
                    "Name": s.get("stockName", ""),
                    "Amount": amount_krw,
                    "ChagesRatio": change_pct,
                })

            if len(stocks) < page_size:
                break
            page += 1
        except Exception:
            break

    return pd.DataFrame(rows)


def fetch_investor_supply(ticker: str, days: int = 20) -> tuple[str, dict]:
    """네이버 금융에서 최근 5거래일 + 20거래일 누적 외인·기관 수급을 수집합니다."""
    url = f"https://m.stock.naver.com/api/stock/{ticker}/trend?pageSize={days}&page=1"
    empty_detail = {
        "foreign_5d": [],
        "organ_5d": [],
        "foreign_sum_5d": 0,
        "organ_sum_5d": 0,
        "foreign_sum_20d": 0,
        "organ_sum_20d": 0,
        "foreign_buy_days_5d": 0,
        "organ_buy_days_5d": 0,
        "foreign_buy_days_20d": 0,
        "organ_buy_days_20d": 0,
        "foreign_ratio": "N/A",
    }

    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return "수급 데이터 조회 실패", empty_detail
        data = resp.json()
        if not isinstance(data, list) or not data:
            return "수급 데이터 없음", empty_detail

        def parse_int(val):
            return int(re.sub(r"[^0-9\-]", "", str(val)) or "0")

        recent_20 = data[:days]
        recent_5 = data[:5]

        frgn_20 = [parse_int(d.get("foreignerPureBuyQuant", 0)) for d in recent_20]
        org_20 = [parse_int(d.get("organPureBuyQuant", 0)) for d in recent_20]
        frgn_5 = frgn_20[:len(recent_5)]
        org_5 = org_20[:len(recent_5)]
        frgn_ratio = recent_20[0].get("foreignerHoldRatio", "N/A")

        f5_sum, o5_sum = sum(frgn_5), sum(org_5)
        f20_sum, o20_sum = sum(frgn_20), sum(org_20)
        f5_days = sum(1 for v in frgn_5 if v > 0)
        o5_days = sum(1 for v in org_5 if v > 0)
        f20_days = sum(1 for v in frgn_20 if v > 0)
        o20_days = sum(1 for v in org_20 if v > 0)

        summary = (
            f"[최근 {len(recent_5)}일] 외인 {f5_sum:+,}주({f5_days}/{len(recent_5)}일 순매수), "
            f"기관 {o5_sum:+,}주({o5_days}/{len(recent_5)}일 순매수) | "
            f"[최근 {len(recent_20)}일 누적] 외인 {f20_sum:+,}주({f20_days}/{len(recent_20)}일), "
            f"기관 {o20_sum:+,}주({o20_days}/{len(recent_20)}일) | 외인보유비중 {frgn_ratio}"
        )
        detail = {
            "foreign_5d": list(reversed(frgn_5)),
            "organ_5d": list(reversed(org_5)),
            "foreign_sum_5d": f5_sum,
            "organ_sum_5d": o5_sum,
            "foreign_sum_20d": f20_sum,
            "organ_sum_20d": o20_sum,
            "foreign_buy_days_5d": f5_days,
            "organ_buy_days_5d": o5_days,
            "foreign_buy_days_20d": f20_days,
            "organ_buy_days_20d": o20_days,
            "foreign_ratio": frgn_ratio,
        }
        return summary, detail
    except Exception as e:
        return f"수급 조회 오류: {e}", empty_detail


def fetch_stock_news(ticker: str, limit: int = 7) -> list[dict]:
    """네이버 금융에서 종목 최신 뉴스 헤드라인을 수집합니다."""
    url = f"https://m.stock.naver.com/api/news/stock/{ticker}?pageSize={limit}&page=1"
    news_list = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return news_list
        data = resp.json()
        if not isinstance(data, list):
            return news_list

        for cluster in data:
            items = cluster.get("items", [cluster]) if isinstance(cluster, dict) else []
            for item in items:
                title = item.get("title") or item.get("tit") or ""
                dt = item.get("datetime") or item.get("dt") or ""
                if title:
                    clean_title = html.unescape(re.sub(r"<[^>]+>", "", str(title))).strip()
                    dt_str = str(dt)
                    if len(dt_str) >= 8 and dt_str[:8].isdigit():
                        dt_fmt = f"{dt_str[:4]}-{dt_str[4:6]}-{dt_str[6:8]}"
                    else:
                        dt_fmt = dt_str
                    news_list.append({"date": dt_fmt, "title": clean_title})
                if len(news_list) >= limit:
                    break
            if len(news_list) >= limit:
                break
    except Exception:
        pass
    return news_list


def fetch_stock_fundamentals(ticker: str) -> dict:
    """네이버 금융 integration API에서 시가총액, PER, PBR, 최근 영업이익 등 재무 요약을 수집합니다."""
    url = f"https://m.stock.naver.com/api/stock/{ticker}/integration"
    result = {
        "market_cap": "N/A",
        "per": "N/A",
        "pbr": "N/A",
        "operating_income": "N/A",
        "summary": "재무 정보 조회 불가",
    }
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return result
        data = resp.json()

        # totalInfos에서 시가총액, PER, PBR 추출
        for info in data.get("totalInfos", []):
            code = str(info.get("code", "")).lower()
            key = str(info.get("key", ""))
            val = str(info.get("value", "N/A")).strip()
            if code == "marketvalue" or "시가총액" in key:
                result["market_cap"] = val
            elif code == "per" or key == "PER":
                result["per"] = val
            elif code == "pbr" or key == "PBR":
                result["pbr"] = val

        # 최근 연간/분기 영업이익 추출 시도
        finance = data.get("financeInfo") or {}
        rows = finance.get("rowList") or []
        for row in rows:
            title = str(row.get("title", ""))
            if "영업이익" in title and "률" not in title:
                cols = row.get("columns") or {}
                valid_vals = []
                for period_key, col_obj in cols.items():
                    v = col_obj.get("value") if isinstance(col_obj, dict) else col_obj
                    if v not in (None, "", "-"):
                        valid_vals.append(f"{period_key}:{v}억")
                if valid_vals:
                    result["operating_income"] = ", ".join(valid_vals[-3:])
                break

        result["summary"] = (
            f"시총 {result['market_cap']} | PER {result['per']} | PBR {result['pbr']} | "
            f"영업이익({result['operating_income']})"
        )
    except Exception:
        pass
    return result


# ---------------------------------------------------------
# 3. 기술적 지표 계산 (BB, RSI, 스토캐스틱, 60/120일선, 거래량 비율)
# ---------------------------------------------------------
def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """볼린저밴드(ddof=0), RSI(14), 스토캐스틱(12,5,5), 20·60·120일선, 거래량 변화율 계산"""
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float)

    # 1. 볼린저밴드 (20, 2) - HTS 표준 ddof=0
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std(ddof=0)
    df["MA20"] = ma20
    df["BB_upper"] = ma20 + (std20 * 2)
    df["BB_lower"] = ma20 - (std20 * 2)

    # 2. 중장기 이동평균선 (60일, 120일)
    df["MA60"] = close.rolling(60).mean()
    df["MA120"] = close.rolling(120).mean()

    # 3. 거래량 20일 평균 대비 비율
    vol_ma20 = vol.rolling(20).mean().replace(0, float("nan"))
    df["VOL_RATIO_20"] = vol / vol_ma20

    # 4. RSI (14) - Wilder 방식
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))

    # 5. 스토캐스틱 슬로우 (12, 5, 5)
    low_n = low.rolling(12).min()
    high_n = high.rolling(12).max()
    denom = (high_n - low_n).replace(0, float("nan"))
    fast_k = (close - low_n) / denom * 100
    df["STOCH_K"] = fast_k.rolling(5).mean()
    df["STOCH_D"] = df["STOCH_K"].rolling(5).mean()

    return df


def classify_ma_alignment(close_val: float, ma20: float, ma60: float, ma120: float) -> str:
    """20·60·120일선 배열 상태를 분류합니다."""
    if pd.isna(ma60):
        return "데이터부족"
    if pd.isna(ma120):
        return "60일선 상회" if close_val >= ma60 else "60일선 하회"
    if ma20 >= ma60 >= ma120:
        return "정배열 (상승추세)"
    if close_val >= ma60 and ma60 >= ma120:
        return "중기 정배열 눌림목"
    if ma20 < ma60 < ma120:
        return "역배열 (하락추세)"
    return "혼조/박스권"


# ---------------------------------------------------------
# 4. AI 분석 (5영업일 의무보유 · 중기 스윙 특화 + 2분류 JSON 출력)
# ---------------------------------------------------------
STRATEGY_LABELS = {
    "short_swing": "⚡ 단기 스윙 (5~10일)",
    "mid_hold": "🛡️ 중기 보유 (1개월+)",
    "avoid": "⛔ 진입금지",
}


def analyze_with_ai(
    client,
    row_data: dict,
    supply_summary: str,
    fundamentals: dict,
    news_list: list[dict],
    market_context: dict,
) -> tuple[dict, str]:
    """
    '최소 5영업일 의무 보유(단기 손절 불가) + 1개월 이상 스윙 가능' 조건에 맞춘
    Gemini AI 구조화(JSON) 평가 및 2분류 추천을 수행합니다.
    """
    news_text = (
        "\n".join([f"  - [{n['date']}] {n['title']}" for n in news_list])
        if news_list
        else "  - 최근 주요 뉴스 없음"
    )
    kospi = market_context.get("KOSPI", {})
    kosdaq = market_context.get("KOSDAQ", {})

    prompt = f"""
너는 한국 주식 스윙 트레이딩 전문 리스크 매니저이자 애널리스트야.

[투자자의 핵심 매매 제약 — 반드시 판단의 최우선 기준으로 삼을 것]
1. 매수 후 **최소 5영업일 동안은 매도(손절 포함)가 절대 불가능**하다.
2. 목표는 스윙 트레이딩이며, 추세와 펀더멘털이 받쳐주면 **1개월 이상 장기 보유**하는 것은 괜찮다.
3. 따라서 1~2일 기술적 반등 후 다시 급락하는 '데드캣 바운스'나 유상증자·CB·실적쇼크·역배열 투매 종목은 철저히 걸러내야 한다.

[당일 시장 온도계]
- 코스피: {kospi.get('close')} ({kospi.get('change_pct')}%)
- 코스닥: {kosdaq.get('close')} ({kosdaq.get('change_pct')}%)

[종목 기술적 지표 & 추세]
- 종목명: {row_data['종목명']} ({row_data['티커']}) / 시장: {row_data['시장']}
- 종가: {row_data['종가']:,}원 (등락률 {row_data['등락률(%)']}%, 캔들: {row_data['캔들']})
- 거래대금: {row_data['거래대금(억)']}억 원 / 거래량(20일 평균 대비): {row_data['거래량비율(20일평균대비)']}배
- 볼린저밴드 하단 대비: {row_data['BB하단대비(%)']}% | RSI(14): {row_data['RSI']} | 스토캐스틱 K/D: {row_data['STOCH_K']} / {row_data['STOCH_D']}
- 중장기 추세: {row_data['이평선배열']} | 60일선 이격도: {row_data['MA60이격도(%)']}% (60일선 기울기: {row_data['MA60기울기']}) | 120일선 이격도: {row_data['MA120이격도(%)']}%

[외인·기관 수급 (5일 단기 + 20일 누적)]
- {supply_summary}

[재무·밸류에이션 요약]
- {fundamentals.get('summary', '정보 없음')}

[최근 종목 뉴스 헤드라인]
{news_text}

[판단 절차 (자기 반박 필수)]
1단계: 먼저 뉴스에서 유상증자, 전환사채(CB), 실적 쇼크, 최대주주 변경, 횡령/배임, 관리종목 등 치명적 악재가 있는지 확인하라.
2단계: 최종 등급을 정하기 전에, **"매수 직후 5영업일간 손절하지 못한 채 -5~-10% 밀릴 수 있는 리스크 요인"**을 반드시 2가지 이상 찾아 `risks`에 적어라.
3단계: 위 리스크를 감안했을 때 이 종목을 아래 3가지 전략 유형 중 하나로 명확히 분류하라.
  - "short_swing": 중기 추세는 횡보/약세이나 단기 과매도+단기 수급 유입으로 5~10영업일 기술적 반등 후 청산이 적합한 종목
  - "mid_hold": 60·120일선 정배열/지지 + 20일 누적 수급 양호 + 실적 흑자/저평가로 5일간 흔들려도 1개월 이상 중기 보유할 만한 종목
  - "avoid": 치명적 악재, 역배열 하락추세 투매, 적자 잡주, 외인·기관 동반 이탈 등으로 5영업일 락업 보유가 위험한 종목

반드시 아래 JSON 스키마로만 응답하라 (추가 설명 텍스트 금지):
{{
  "strategy_type": "short_swing | mid_hold | avoid 중 택1",
  "grade": "강력관심 | 분할매수 적합 | 관망 | 진입금지 중 택1",
  "score": 0~100 사이 정수,
  "downside_risk_5d": "낮음 | 보통 | 높음 중 택1",
  "bad_news_flag": true 또는 false,
  "mid_term_trend": "중기 추세 1줄 진단 (예: 60·120일선 정배열 눌림목)",
  "fundamental_check": "재무·뉴스 안전성 1줄 요약",
  "swing_target_period": "권장 보유 기간 (예: 5~10영업일 단기 스윙 / 1~3개월 중기 보유 / 진입 보류)",
  "risks": ["5일 의무보유 관점 리스크1", "리스크2"],
  "reason": "최종 판단 핵심 근거 2줄 요약"
}}
"""

    fallback_struct = {
        "strategy_type": "avoid",
        "grade": "관망",
        "score": 50,
        "downside_risk_5d": "보통",
        "bad_news_flag": False,
        "mid_term_trend": row_data.get("이평선배열", "분석 불가"),
        "fundamental_check": fundamentals.get("summary", "확인 필요"),
        "swing_target_period": "관망",
        "risks": ["AI 응답 파싱 오류로 수동 확인 필요"],
        "reason": "AI 분석 결과를 정상적으로 불러오지 못했습니다.",
    }

    try:
        response = client.models.generate_content(
            model=AI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        raw_text = (response.text or "").strip()
        # 혹시 코드블록이 감싸져 있을 경우 제거
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE).strip()
        parsed = json.loads(raw_text)

        st_type = parsed.get("strategy_type", "avoid")
        if st_type not in STRATEGY_LABELS:
            st_type = "avoid"

        structured = {
            "strategy_type": st_type,
            "strategy_label": STRATEGY_LABELS[st_type],
            "grade": str(parsed.get("grade", "관망")),
            "score": int(parsed.get("score", 50)),
            "downside_risk_5d": str(parsed.get("downside_risk_5d", "보통")),
            "bad_news_flag": bool(parsed.get("bad_news_flag", False)),
            "mid_term_trend": str(parsed.get("mid_term_trend", "")),
            "fundamental_check": str(parsed.get("fundamental_check", "")),
            "swing_target_period": str(parsed.get("swing_target_period", "")),
            "risks": parsed.get("risks", []) if isinstance(parsed.get("risks"), list) else [str(parsed.get("risks", ""))],
            "reason": str(parsed.get("reason", "")),
        }

        # 기존 대시보드/터미널 호환용 텍스트 요약 생성
        risks_str = " / ".join(structured["risks"])
        readable = (
            f"1. 전략 분류: {structured['strategy_label']} | 판단 등급: {structured['grade']} ({structured['score']}점)\n"
            f"2. 5일 하방리스크: {structured['downside_risk_5d']} | 악재감지: {'있음⚠️' if structured['bad_news_flag'] else '없음'} | 권장보유: {structured['swing_target_period']}\n"
            f"3. 핵심 근거: {structured['reason']}\n"
            f"4. 리스크(자기반박): {risks_str}"
        )
        return structured, readable

    except Exception as e:
        fallback_struct["strategy_label"] = STRATEGY_LABELS["avoid"]
        fallback_struct["reason"] = f"AI 분석 오류: {e}"
        return fallback_struct, f"AI 분석 오류: {e}"


# ---------------------------------------------------------
# 5. 히스토리(history/YYYY-MM-DD.json & index.json) 저장
# ---------------------------------------------------------
def save_results_with_history(base_dir: str, today_str: str, payload: dict):
    """최신 screener_results.json과 날짜별 history/YYYY-MM-DD.json, history/index.json을 저장합니다."""
    # 1) 최신본 저장 (기존 호환성)
    latest_path = os.path.join(base_dir, "screener_results.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 2) history 폴더에 날짜별 저장
    history_dir = os.path.join(base_dir, "history")
    os.makedirs(history_dir, exist_ok=True)
    dated_path = os.path.join(history_dir, f"{today_str}.json")
    with open(dated_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 3) history/index.json 갱신 (날짜 내림차순)
    date_files = sorted(
        [
            fname[:-5]
            for fname in os.listdir(history_dir)
            if re.match(r"^\d{4}-\d{2}-\d{2}\.json$", fname)
        ],
        reverse=True,
    )
    index_payload = {
        "latest": date_files[0] if date_files else today_str,
        "dates": date_files,
        "updated_at": payload.get("updated_at", ""),
    }
    index_path = os.path.join(history_dir, "index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_payload, f, ensure_ascii=False, indent=2)

    print(f"✅ 최신 결과 저장: {latest_path}")
    print(f"✅ 날짜별 히스토리 저장: {dated_path} (총 {len(date_files)}일 누적)")


# ---------------------------------------------------------
# 6. 메인 실행 파이프라인
# ---------------------------------------------------------
def run_screener():
    kst = datetime.timezone(datetime.timedelta(hours=9))
    now_kst = datetime.datetime.now(kst)
    today_str = now_kst.strftime("%Y-%m-%d")
    start_date = (now_kst - datetime.timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")

    print(f"=== 국내 주식 2-트랙 스윙 스크리너 시작 ({today_str} KST) ===")
    market_context = fetch_market_context()
    print(
        f"시장 온도계 | KOSPI: {market_context['KOSPI']['close']} ({market_context['KOSPI']['change_pct']}%) "
        f"/ KOSDAQ: {market_context['KOSDAQ']['close']} ({market_context['KOSDAQ']['change_pct']}%)"
    )

    kospi_df = fetch_naver_listing("KOSPI")
    kosdaq_df = fetch_naver_listing("KOSDAQ")
    listing = pd.concat([kospi_df, kosdaq_df], ignore_index=True)

    if listing.empty:
        print("종목 목록을 불러오지 못했습니다.")
        return

    candidates = listing[listing["Amount"] >= MIN_TRADING_VALUE].copy()
    candidates = candidates[
        ~candidates.apply(lambda r: is_excluded_stock(r["Code"], r["Name"]), axis=1)
    ].reset_index(drop=True)

    total = len(candidates)
    print(f"거래대금 {MIN_TRADING_VALUE // 100_000_000}억 이상(필터 후): {total}개 종목 1차 스캔 시작")

    matched_map = {}
    success_count = 0
    error_count = 0

    for _, row in candidates.iterrows():
        ticker = str(row["Code"])
        name = str(row["Name"])
        market = str(row["Market"])
        amount_krw = float(row["Amount"])

        try:
            change_pct = float(row["ChagesRatio"])
            if abs(change_pct) > 30.5 or change_pct < MIN_DAILY_CHANGE_PCT:
                continue

            df = fdr.DataReader(ticker, start_date)
            if df is None or len(df) < 65:
                continue

            df = calc_indicators(df.copy())
            last, prev = df.iloc[-1], df.iloc[-2]
            if pd.isna(last["BB_lower"]) or pd.isna(last["RSI"]) or pd.isna(last["STOCH_K"]) or pd.isna(prev["STOCH_D"]):
                continue

            success_count += 1
            close_val = float(last["Close"])
            open_val = float(last["Open"])
            is_bullish = close_val >= open_val
            candle_str = "양봉" if close_val > open_val else ("도지" if close_val == open_val else "음봉")

            # 60일·120일선 이격도 및 60일선 기울기 (최근 5거래일 비교)
            ma60 = float(last["MA60"]) if not pd.isna(last["MA60"]) else None
            ma120 = float(last["MA120"]) if not pd.isna(last["MA120"]) else None
            ma60_prev5 = float(df["MA60"].iloc[-6]) if len(df) >= 66 and not pd.isna(df["MA60"].iloc[-6]) else None

            ma60_disp = round((close_val / ma60 - 1) * 100, 2) if ma60 else None
            ma120_disp = round((close_val / ma120 - 1) * 100, 2) if ma120 else None
            if ma60 and ma60_prev5:
                slope_pct = (ma60 / ma60_prev5 - 1) * 100
                ma60_slope = "상승" if slope_pct > 0.3 else ("하락" if slope_pct < -0.3 else "횡보")
            else:
                ma60_slope = "횡보"

            ma_align = classify_ma_alignment(close_val, float(last["MA20"]), last["MA60"], last["MA120"])
            vol_ratio = round(float(last["VOL_RATIO_20"]), 2) if not pd.isna(last["VOL_RATIO_20"]) else 1.0

            # 조건 1 & 조건 2 판별
            hit_c1 = (
                (close_val <= last["BB_lower"] * C1_BB_TOLERANCE)
                and (last["RSI"] <= C1_MAX_RSI)
                and (is_bullish if C1_REQUIRE_BULLISH_CANDLE else True)
            )
            hit_c2 = (
                (last["RSI"] <= C2_MAX_RSI)
                and (prev["STOCH_K"] < prev["STOCH_D"])
                and (last["STOCH_K"] >= last["STOCH_D"])
            )

            if hit_c1 or hit_c2:
                conds = []
                if hit_c1:
                    conds.append("조건1")
                if hit_c2:
                    conds.append("조건2")

                matched_map[ticker] = {
                    "시장": market,
                    "티커": ticker,
                    "종목명": name,
                    "종가": int(close_val),
                    "등락률(%)": round(change_pct, 2),
                    "거래대금(억)": round(amount_krw / 100_000_000, 1),
                    "거래량비율(20일평균대비)": vol_ratio,
                    "캔들": candle_str,
                    "BB하단대비(%)": round((close_val / last["BB_lower"] - 1) * 100, 2),
                    "RSI": round(float(last["RSI"]), 1),
                    "STOCH_K": round(float(last["STOCH_K"]), 1),
                    "STOCH_D": round(float(last["STOCH_D"]), 1),
                    "MA60이격도(%)": ma60_disp,
                    "MA120이격도(%)": ma120_disp,
                    "MA60기울기": ma60_slope,
                    "이평선배열": ma_align,
                    "통과조건": conds,
                    "골든크로스": bool((prev["STOCH_K"] < prev["STOCH_D"]) and (last["STOCH_K"] >= last["STOCH_D"])),
                }
        except Exception as e:
            error_count += 1
            print(f"[에러] {name}({ticker}): {e}")
            continue

    print(f"1차 필터 완료 (성공: {success_count}개 / 에러: {error_count}개 / 통과: {len(matched_map)}개)")

    use_ai = bool(GEMINI_API_KEY)
    client = genai.Client(api_key=GEMINI_API_KEY) if use_ai else None

    export_items = []
    for ticker, r in matched_map.items():
        supply_summary, supply_detail = fetch_investor_supply(ticker, days=20)
        fundamentals = fetch_stock_fundamentals(ticker)
        news_list = fetch_stock_news(ticker, limit=7)

        if use_ai and client:
            ai_struct, ai_text = analyze_with_ai(
                client, r, supply_summary, fundamentals, news_list, market_context
            )
        else:
            ai_struct = {
                "strategy_type": "avoid",
                "strategy_label": "AI 미실행",
                "grade": "관망",
                "score": 0,
                "downside_risk_5d": "보통",
                "bad_news_flag": False,
                "mid_term_trend": r["이평선배열"],
                "fundamental_check": fundamentals.get("summary", ""),
                "swing_target_period": "수동 확인",
                "risks": ["GEMINI_API_KEY 미설정"],
                "reason": "API 키가 설정되지 않아 정량 데이터만 수집되었습니다.",
            }
            ai_text = "GEMINI_API_KEY 미설정"

        print(f"▶ {r['종목명']}({ticker}) | {ai_struct['strategy_label']} | {ai_struct['grade']}({ai_struct['score']}점)")

        export_items.append({
            **r,
            "수급요약": supply_summary,
            "수급상세": supply_detail,
            "재무요약": fundamentals,
            "최근뉴스": news_list,
            "AI분석_구조화": ai_struct,
            "AI분석": ai_text,
        })

    # AI 점수 높은 순으로 정렬
    export_items.sort(key=lambda x: x.get("AI분석_구조화", {}).get("score", 0), reverse=True)

    output_payload = {
        "date": today_str,
        "updated_at": now_kst.strftime("%Y-%m-%d %H:%M KST"),
        "market_context": market_context,
        "total_scanned": total,
        "success_count": success_count,
        "error_count": error_count,
        "stocks": export_items,
    }

    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_results_with_history(base_dir, today_str, output_payload)


if __name__ == "__main__":
    run_screener()
