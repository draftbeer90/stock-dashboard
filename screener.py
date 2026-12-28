import datetime
import json
import os
import re
import requests
import pandas as pd
import FinanceDataReader as fdr
from google import genai

# ---------------------------------------------------------
# 0. Gemini AI API 키 설정 (GitHub Secrets에서 자동 로드)
# ---------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
AI_MODEL = "gemini-3.5-flash-lite"

# ---------------------------------------------------------
# 1. 공통 및 2-트랙 필터 설정값 (100억 기준 개선판)
# ---------------------------------------------------------
MIN_TRADING_VALUE = 10_000_000_000  # 최소 당일 거래대금 (100억 원으로 완화)
LOOKBACK_DAYS = 150                 # 차트 계산용 과거 조회 일수 (60일선·RSI 안정화)
MIN_DAILY_CHANGE = -5.0             # 당일 -5% 초과 폭락주('떨어지는 칼날') 공통 제외

# [조건 1] 볼린저밴드 하단 지지 + 떨어지는 칼날 방지
C1_BB_TOLERANCE = 1.02              # 볼린저밴드 하단 +2% 이내
C1_MAX_RSI = 45                     # RSI 45 이하 (과매도~단기 눌림 구간)

# [조건 2] RSI 과매도 + 스토캐스틱 골든크로스 (반등 초입 포착)
C2_MAX_RSI = 38                     # RSI 38 이하 (소폭 완화) + 스토캐스틱 골든크로스

# 제외할 종목명 키워드 및 국내 주요 ETF 브랜드 패턴
EXCLUDE_NAME_PATTERNS = [
    r"스팩", r"SPAC", r"리츠", r"REIT", r"투자회사", r"선박투자",
    r"맥쿼리인프라", r"인프라투융자", r"부동산투자", r"ETN", r"ETF",
    r"^(KODEX|TIGER|ACE|RISE|KBSTAR|SOL|HANARO|PLUS|KOSEF|ARIRANG|KIWOOM|TIMEFOLIO|KoAct|1Q|WON|히어로즈|마이티|파워|TREX|VITA|BNK|UNICORN|에셋플러스|마이다스)",
]
EXCLUDE_REGEX = re.compile("|".join(EXCLUDE_NAME_PATTERNS), re.IGNORECASE)


# ---------------------------------------------------------
# 2. 데이터 수집 및 지표 계산 함수
# ---------------------------------------------------------
def is_excluded_stock(ticker: str, name: str) -> bool:
    """티커 끝자리(우선주 제외) 및 종목명 패턴으로 제외 대상 판별"""
    if not ticker or not name or not isinstance(name, str):
        return True
    # 국내 보통주는 6자리 티커 끝자리가 '0'
    if not str(ticker).endswith("0"):
        return True
    return bool(EXCLUDE_REGEX.search(name))


def fetch_naver_listing(market: str) -> pd.DataFrame:
    """KRX를 거치지 않고 네이버 금융 모바일 API에서 전 종목 목록·거래대금을 가져옵니다."""
    rows = []
    headers = {"User-Agent": "Mozilla/5.0"}
    page = 1
    page_size = 100

    while True:
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize={page_size}"
        try:
            resp = requests.get(url, headers=headers, timeout=10)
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


def fetch_investor_supply(ticker: str, days: int = 5) -> tuple[str, dict]:
    """네이버 금융 모바일 API에서 최근 N거래일 외인·기관 순매수 요약과 원본 데이터를 가져옵니다."""
    url = f"https://m.stock.naver.com/api/stock/{ticker}/trend"
    headers = {"User-Agent": "Mozilla/5.0"}
    empty_detail = {
        "foreign_5d": [],
        "organ_5d": [],
        "foreign_sum": 0,
        "organ_sum": 0,
        "foreign_ratio": "N/A",
    }

    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code != 200:
            return "수급 데이터 조회 실패", empty_detail
        data = resp.json()
        if not isinstance(data, list) or not data:
            return "수급 데이터 없음", empty_detail

        recent = data[:days]

        def parse_int(val):
            return int(re.sub(r"[^0-9\-]", "", str(val)) or "0")

        frgn_vals = [parse_int(d.get("foreignerPureBuyQuant", 0)) for d in recent]
        org_vals = [parse_int(d.get("organPureBuyQuant", 0)) for d in recent]
        frgn_ratio = recent[0].get("foreignerHoldRatio", "N/A")

        frgn_sum = sum(frgn_vals)
        org_sum = sum(org_vals)
        frgn_days = sum(1 for v in frgn_vals if v > 0)
        org_days = sum(1 for v in org_vals if v > 0)

        summary = (
            f"최근 {len(recent)}거래일 합계: "
            f"외국인 {frgn_sum:+,}주 (순매수 {frgn_days}/{len(recent)}일, 보유비중 {frgn_ratio}), "
            f"기관 {org_sum:+,}주 (순매수 {org_days}/{len(recent)}일)"
        )
        detail = {
            "foreign_5d": list(reversed(frgn_vals)),  # 과거 -> 최신 순 (차트용)
            "organ_5d": list(reversed(org_vals)),
            "foreign_sum": frgn_sum,
            "organ_sum": org_sum,
            "foreign_ratio": frgn_ratio,
        }
        return summary, detail
    except Exception as e:
        return f"수급 조회 오류: {e}", empty_detail


def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """볼린저밴드(20, 2 - HTS 기준 ddof=0), RSI(14), 스토캐스틱 슬로우(12, 5, 5), 60일 이평선 계산"""
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    # 1. 볼린저밴드 (20, 2) - HTS/트레이딩뷰 표준(모표준편차 ddof=0)
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std(ddof=0)
    df["BB_upper"] = ma20 + (std20 * 2)
    df["BB_lower"] = ma20 - (std20 * 2)

    # 2. 중기 추세 참고용 60일 이동평균선
    df["MA60"] = close.rolling(60).mean()

    # 3. RSI (14) - Wilder 방식
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))

    # 4. 스토캐스틱 슬로우 (12, 5, 5)
    low_n = low.rolling(12).min()
    high_n = high.rolling(12).max()
    denom = (high_n - low_n).replace(0, float("nan"))
    fast_k = (close - low_n) / denom * 100
    df["STOCH_K"] = fast_k.rolling(5).mean()
    df["STOCH_D"] = df["STOCH_K"].rolling(5).mean()

    return df


def analyze_with_ai(client, row_data: dict, supply_summary: str) -> str:
    """Gemini AI로 기술적 지표 + 60일선 추세 + 외인·기관 수급을 종합해 다음 날 시초가 관점으로 평가합니다."""
    prompt = f"""
너는 국내 주식 단기/스윙 매매 보조 분석가야.
아래 종목은 장 마감 후 기술적 지표 스크리너를 통과한 후보 종목이며, 다음 날 시초가 매수 여부를 결정하기 위해 평가해줘.

[종목 정보 및 지표]
- 종목명: {row_data['종목명']} ({row_data['티커']}) / 시장: {row_data['시장']}
- 종가: {row_data['종가']:,}원 (등락률 {row_data['등락률(%)']}% / 당일캔들: {row_data['당일캔들']})
- 거래대금: {row_data['거래대금(억)']}억 원
- 중기 추세: {row_data['추세']}
- 볼린저밴드 하단 대비: {row_data['BB하단대비(%)']}%
- RSI(14): {row_data['RSI']}
- 스토캐스틱 K: {row_data['STOCH_K']} / D: {row_data['STOCH_D']} (골든크로스: {row_data['골든크로스']})

[최근 외인·기관 수급]
{supply_summary}

판단 기준:
- 상승 눌림목(60일선 위) + 양봉/아래꼬리 지지 + 외인·기관 순매수 유입이면 긍정적으로 평가
- 60일선 아래 역배열이거나 외인·기관이 모두 매도 우위면 보수적으로 평가

아래 형식으로만 간결하게 답변해줘:
1. 판단 등급: (강력관심 / 분할매수 고려 / 관망 중 택1)
2. 핵심 근거: (지표, 추세, 수급의 일치/불일치 여부 2줄 요약)
3. 리스크 요인: (내일 시초가 대응 시 주의할 점 1줄)
"""
    try:
        response = client.models.generate_content(
            model=AI_MODEL,
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        return f"AI 분석 오류: {e}"


# ---------------------------------------------------------
# 3. 메인 실행 함수
# ---------------------------------------------------------
def run_screener():
    kst = datetime.timezone(datetime.timedelta(hours=9))
    now_kst = datetime.datetime.now(kst)
    today_str = now_kst.strftime("%Y-%m-%d")
    start_date = (now_kst - datetime.timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")

    print(f"=== 국내 주식 2-트랙 스크리너 시작 ({today_str} KST) ===")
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
    print(f"거래대금 {MIN_TRADING_VALUE // 100_000_000}억 이상(제외 종목·ETF·우선주 필터 후): {total}개 종목 분석 시작")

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
            # 정리매매(±30% 초과) 및 당일 폭락주(-5% 미만) 제외
            if abs(change_pct) > 30.5 or change_pct < MIN_DAILY_CHANGE:
                continue

            df = fdr.DataReader(ticker, start_date)
            if df is None or len(df) < 30:
                continue

            df = calc_indicators(df.copy())
            last, prev = df.iloc[-1], df.iloc[-2]
            if (
                pd.isna(last["BB_lower"])
                or pd.isna(last["RSI"])
                or pd.isna(last["STOCH_K"])
                or pd.isna(prev["STOCH_D"])
            ):
                continue

            success_count += 1

            # 당일 캔들(양봉/음봉) 및 60일선 추세 판별
            is_bullish = bool(float(last["Close"]) >= float(last["Open"]))
            candle_label = "양봉(지지)" if is_bullish else "음봉"

            if not pd.isna(last["MA60"]):
                trend_label = "상승눌림목(60일선 위)" if float(last["Close"]) >= float(last["MA60"]) else "역배열반등(60일선 아래)"
            else:
                trend_label = "추세미확인"

            is_golden = bool((prev["STOCH_K"] < prev["STOCH_D"]) and (last["STOCH_K"] >= last["STOCH_D"]))

            row_data = {
                "시장": market,
                "티커": ticker,
                "종목명": name,
                "종가": int(last["Close"]),
                "등락률(%)": round(change_pct, 2),
                "거래대금(억)": round(amount_krw / 100_000_000, 1),
                "BB하단대비(%)": round((last["Close"] / last["BB_lower"] - 1) * 100, 2),
                "RSI": round(float(last["RSI"]), 1),
                "STOCH_K": round(float(last["STOCH_K"]), 1),
                "STOCH_D": round(float(last["STOCH_D"]), 1),
                "추세": trend_label,
                "당일캔들": candle_label,
            }

            # [조건 1] BB 하단 +2% 이내 + RSI 45 이하 + 당일 양봉 마감 (떨어지는 칼날 방지)
            hit_c1 = (
                (last["Close"] <= last["BB_lower"] * C1_BB_TOLERANCE)
                and (last["RSI"] <= C1_MAX_RSI)
                and is_bullish
            )

            # [조건 2] RSI 38 이하 + 스토캐스틱 골든크로스 (반등 초입)
            hit_c2 = (last["RSI"] <= C2_MAX_RSI) and is_golden

            if hit_c1 or hit_c2:
                conds = []
                if hit_c1:
                    conds.append("조건1")
                if hit_c2:
                    conds.append("조건2")
                matched_map[ticker] = {
                    **row_data,
                    "통과조건": conds,
                    "골든크로스": is_golden,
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
        supply_summary, supply_detail = fetch_investor_supply(ticker, days=5)
        ai_result = analyze_with_ai(client, r, supply_summary) if (use_ai and client) else ""
        export_items.append({
            **r,
            "수급요약": supply_summary,
            "수급상세": supply_detail,
            "AI분석": ai_result,
        })

    output_payload = {
        "date": today_str,
        "updated_at": now_kst.strftime("%Y-%m-%d %H:%M KST"),
        "total_scanned": total,
        "success_count": success_count,
        "error_count": error_count,
        "stocks": export_items,
    }
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screener_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)
    print(f"결과 파일 저장 완료: {output_path} ({len(export_items)}종목)")


if __name__ == "__main__":
    run_screener()
