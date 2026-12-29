import datetime
import email.utils
import html
import json
import os
import random
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
import requests
import pandas as pd
import FinanceDataReader as fdr
from google import genai
from google.genai import types

# ---------------------------------------------------------
# 0. Gemini AI API 키 및 모델(자동 폴백) 설정
# ---------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
AI_MODEL = os.environ.get("AI_MODEL", "gemini-3.5-flash-lite")
# 503(과부하) 지속 시 자동으로 시도할 예비 모델 목록
FALLBACK_MODELS = [
    AI_MODEL,
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
]
MODEL_CANDIDATES = list(dict.fromkeys(FALLBACK_MODELS))

# ---------------------------------------------------------
# 1. 공통 및 2-트랙 필터 설정값
# ---------------------------------------------------------
MIN_TRADING_VALUE = 10_000_000_000  # 최소 당일 거래대금 (100억 원)
LOOKBACK_DAYS = 210                 # 120일 이동평균선 계산을 위해 약 140거래일 확보

# [조건 1] 볼린저밴드 하단 눌림목 + 떨어지는 칼날 방지
C1_BB_TOLERANCE = 1.02              # 볼린저밴드 하단 +2% 이내
C1_MAX_RSI = 45                     # RSI 45 이하
C1_REQUIRE_BULLISH_CANDLE = False   # 당일 양봉 필수 조건 해제 (음봉·도지도 포함)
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

BASE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
}


def naver_headers(referer: str = "https://m.stock.naver.com/") -> dict:
    return {
        **BASE_HEADERS,
        "Referer": referer,
        "Accept": "application/json, text/plain, */*",
    }


def decode_naver_html(resp: requests.Response) -> str:
    """네이버 PC 금융 HTML의 인코딩(EUC-KR/CP949 vs UTF-8)을 안전하게 판별해 디코딩합니다."""
    content_type = (resp.headers.get("Content-Type") or "").lower()
    raw = resp.content
    head = raw[:1500].decode("ascii", errors="ignore").lower()
    if "utf-8" in content_type or 'charset="utf-8"' in head or "charset=utf-8" in head:
        return raw.decode("utf-8", errors="replace")
    return raw.decode("cp949", errors="replace")


def strip_html(text: str) -> str:
    """HTML 태그·엔티티·연속 공백을 제거합니다."""
    cleaned = html.unescape(re.sub(r"<[^>]+>", " ", str(text or "")))
    return re.sub(r"\s+", " ", cleaned).strip()


def format_market_cap_from_million(val) -> str:
    """백만 원 단위 시가총액 숫자를 'X조 Y,ZZZ억' 또는 'Y,ZZZ억' 형식으로 변환합니다."""
    try:
        num = float(str(val).replace(",", "").strip())
        if num <= 0:
            return "N/A"
        eok = int(round(num / 100.0))
        if eok >= 10000:
            jo = eok // 10000
            rem = eok % 10000
            return f"{jo}조 {rem:,}억" if rem > 0 else f"{jo}조"
        return f"{eok:,}억"
    except Exception:
        return "N/A"


def extract_operating_income_from_finance_info(finance_info: dict) -> tuple[str, str]:
    """네이버 모바일 financeInfo JSON에서 (최근 영업이익 요약, 최근 ROE)를 추출합니다."""
    op_income = "N/A"
    roe_val = "N/A"
    if not isinstance(finance_info, dict):
        return op_income, roe_val

    title_map = {}
    for t in (finance_info.get("trTitleList") or []):
        if not isinstance(t, dict):
            continue
        k = str(t.get("key", ""))
        label = str(t.get("title", k)).strip().rstrip(".")
        if str(t.get("isConsensus", "N")).upper() == "Y" and "(E)" not in label:
            label = f"{label}(E)"
        title_map[k] = label

    for row in (finance_info.get("rowList") or []):
        if not isinstance(row, dict):
            continue
        row_title = strip_html(row.get("title", ""))
        cols = row.get("columns") or {}
        if not isinstance(cols, dict):
            continue

        if "영업이익" in row_title and "률" not in row_title and "증가" not in row_title and op_income == "N/A":
            valid_vals = []
            for period_key, col_obj in sorted(cols.items(), key=lambda kv: str(kv[0])):
                v = col_obj.get("value") if isinstance(col_obj, dict) else col_obj
                v_str = strip_html(v)
                if v_str not in ("", "-", "N/A", "None"):
                    label = title_map.get(str(period_key), str(period_key))
                    valid_vals.append(f"{label}:{v_str}억")
            if valid_vals:
                op_income = ", ".join(valid_vals[-3:])

        elif row_title.upper() == "ROE" and roe_val == "N/A":
            valid_roe = []
            for period_key, col_obj in sorted(cols.items(), key=lambda kv: str(kv[0])):
                v = col_obj.get("value") if isinstance(col_obj, dict) else col_obj
                v_str = strip_html(v)
                if v_str not in ("", "-", "N/A", "None"):
                    label = title_map.get(str(period_key), str(period_key))
                    valid_roe.append(f"{v_str}%({label})")
            if valid_roe:
                roe_val = valid_roe[-1]

    return op_income, roe_val


def parse_pc_cop_analysis(html_text: str) -> tuple[str, str]:
    """네이버 금융 PC main.naver의 기업실적분석(cop_analysis) 표에서 영업이익과 ROE를 추출합니다."""
    op_income = "N/A"
    roe_val = "N/A"

    sec_match = re.search(
        r'<div class="section cop_analysis">(.*?)</table>',
        html_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not sec_match:
        return op_income, roe_val

    table_html = sec_match.group(1)
    thead_match = re.search(r"<thead[^>]*>(.*?)</thead>", table_html, flags=re.DOTALL | re.IGNORECASE)
    tbody_match = re.search(r"<tbody[^>]*>(.*?)</tbody>", table_html, flags=re.DOTALL | re.IGNORECASE)
    if not thead_match or not tbody_match:
        return op_income, roe_val

    tr_heads = re.findall(r"<tr[^>]*>(.*?)</tr>", thead_match.group(1), flags=re.DOTALL | re.IGNORECASE)
    period_headers = []
    if len(tr_heads) >= 2:
        raw_ths = re.findall(r"<th[^>]*>(.*?)</th>", tr_heads[1], flags=re.DOTALL | re.IGNORECASE)
        period_headers = [strip_html(th) for th in raw_ths]
    if not period_headers:
        period_headers = re.findall(r"\d{4}\.\d{2}(?:\(E\))?", strip_html(thead_match.group(1)))

    annual_count = 4
    if tr_heads:
        m_colspan = re.search(r'colspan=["\']?(\d+)["\']?[^>]*>[^<]*연간', tr_heads[0], flags=re.IGNORECASE)
        if m_colspan:
            annual_count = int(m_colspan.group(1))

    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbody_match.group(1), flags=re.DOTALL | re.IGNORECASE)
    for row_html in rows:
        th_m = re.search(r"<th[^>]*>(.*?)</th>", row_html, flags=re.DOTALL | re.IGNORECASE)
        if not th_m:
            continue
        row_title = strip_html(th_m.group(1))
        tds = [strip_html(td) for td in re.findall(r"<td[^>]*>(.*?)</td>", row_html, flags=re.DOTALL | re.IGNORECASE)]
        if not tds or not period_headers:
            continue

        pairs = list(zip(period_headers, tds))
        annual_pairs = [(p, v) for p, v in pairs[:annual_count] if v not in ("", "-", "N/A")]
        quarter_pairs = [(p, v) for p, v in pairs[annual_count:] if v not in ("", "-", "N/A")]
        chosen = annual_pairs if annual_pairs else quarter_pairs

        if row_title == "영업이익" and chosen and op_income == "N/A":
            op_income = ", ".join([f"{p}:{v}억" for p, v in chosen[-3:]])
        elif row_title.upper().startswith("ROE") and chosen and roe_val == "N/A":
            p, v = chosen[-1]
            roe_val = f"{v}%({p})"

    return op_income, roe_val


def parse_pc_news_html(html_text: str, limit: int = 7) -> list[dict]:
    """네이버 금융 PC 종목뉴스(news_news.naver) HTML에서 뉴스 목록을 행 단위로 안전하게 파싱합니다."""
    news_list = []
    seen = set()
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html_text, flags=re.DOTALL | re.IGNORECASE)
    for row_html in rows:
        title_td = re.search(r'<td[^>]*class="[^"]*title[^"]*"[^>]*>(.*?)</td>', row_html, flags=re.DOTALL | re.IGNORECASE)
        if not title_td:
            continue
        link_m = re.search(r'<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', title_td.group(1), flags=re.DOTALL | re.IGNORECASE)
        if not link_m:
            continue

        raw_href, raw_title = link_m.group(1), link_m.group(2)
        clean_title = strip_html(raw_title)
        if not clean_title or clean_title in seen:
            continue

        date_td = re.search(r'<td[^>]*class="[^"]*date[^"]*"[^>]*>(.*?)</td>', row_html, flags=re.DOTALL | re.IGNORECASE)
        clean_date = ""
        if date_td:
            dm = re.search(r"(\d{4})[.\-/](\d{2})[.\-/](\d{2})", strip_html(date_td.group(1)))
            if dm:
                clean_date = f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}"

        info_td = re.search(r'<td[^>]*class="[^"]*info[^"]*"[^>]*>(.*?)</td>', row_html, flags=re.DOTALL | re.IGNORECASE)
        source = strip_html(info_td.group(1)) if info_td else "네이버뉴스"

        href = html.unescape(raw_href).strip()
        full_url = f"https://finance.naver.com{href}" if href.startswith("/") else href

        seen.add(clean_title)
        news_list.append({
            "date": clean_date,
            "title": clean_title,
            "source": source,
            "url": full_url,
        })
        if len(news_list) >= limit:
            break
    return news_list


# ---------------------------------------------------------
# 2. 데이터 수집 함수 (KRX 미사용 / 네이버 금융 + 다중 폴백)
# ---------------------------------------------------------
def is_excluded_stock(ticker: str, name: str) -> bool:
    """티커(우선주) 및 종목명 기준 제외 대상 여부 확인"""
    if not ticker or not name or not isinstance(name, str):
        return True
    if not str(ticker).endswith("0"):
        return True
    return bool(EXCLUDE_REGEX.search(name))


def fetch_market_context() -> dict:
    """당일 코스피·코스닥 지수 흐름(시장 온도계)을 수집합니다."""
    context = {}
    for idx_code in ["KOSPI", "KOSDAQ"]:
        urls = [
            f"https://polling.finance.naver.com/api/realtime/domestic/index/{idx_code}",
            f"https://m.stock.naver.com/api/index/{idx_code}/basic",
        ]
        fetched = {"close": "N/A", "change_pct": "N/A", "compare": "N/A"}
        for url in urls:
            try:
                resp = requests.get(url, headers=naver_headers(), timeout=10)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                item = data["datas"][0] if isinstance(data, dict) and data.get("datas") else data
                if item and item.get("closePrice"):
                    fetched = {
                        "close": str(item.get("closePrice", "N/A")),
                        "change_pct": str(item.get("fluctuationsRatio", "0")),
                        "compare": str(item.get("compareToPreviousClosePrice", "0")),
                    }
                    break
            except Exception:
                continue
        context[idx_code] = fetched
    return context


def fetch_naver_listing(market: str) -> pd.DataFrame:
    """네이버 금융 모바일 API에서 전 종목 시세·거래대금 목록을 가져옵니다."""
    rows = []
    page = 1
    page_size = 100

    while True:
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize={page_size}"
        try:
            resp = requests.get(url, headers=naver_headers(), timeout=10)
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
        resp = requests.get(
            url,
            headers=naver_headers(f"https://m.stock.naver.com/domestic/stock/{ticker}/total"),
            timeout=10,
        )
        if resp.status_code != 200:
            return f"수급 데이터 조회 실패 (HTTP {resp.status_code})", empty_detail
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


def fetch_stock_news(ticker: str, stock_name: str = "", limit: int = 7) -> list[dict]:
    """
    종목 최신 뉴스 헤드라인을 3단계 폴백으로 수집하고 출처·오류 로그를 남깁니다:
    1차: 네이버 모바일 API -> 2차: 네이버 PC 종목뉴스 HTML -> 3차: Google News RSS
    """
    news_list = []

    # [1차] 네이버 모바일 API
    try:
        url = f"https://m.stock.naver.com/api/news/stock/{ticker}?pageSize={limit}&page=1"
        resp = requests.get(
            url,
            headers=naver_headers(f"https://m.stock.naver.com/domestic/stock/{ticker}/news"),
            timeout=10,
        )
        if resp.status_code != 200:
            print(f"  [뉴스 1차] {ticker} HTTP {resp.status_code}")
        else:
            data = resp.json()
            if isinstance(data, list):
                clusters = data
            elif isinstance(data, dict):
                clusters = data.get("items") or data.get("clusters") or data.get("news") or data.get("result") or []
            else:
                clusters = []
            seen = set()
            for cluster in clusters:
                items = cluster.get("items", [cluster]) if isinstance(cluster, dict) else []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    title = item.get("titleFull") or item.get("title") or item.get("tit") or ""
                    clean_title = strip_html(title)
                    if not clean_title or clean_title in seen:
                        continue

                    dt_str = str(item.get("datetime") or item.get("dt") or item.get("date") or "")
                    dm = re.search(r"(\d{4})[.\-/]?(\d{2})[.\-/]?(\d{2})", dt_str)
                    dt_fmt = f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}" if dm else dt_str[:10]

                    office_id = str(item.get("officeId", "")).strip()
                    article_id = str(item.get("articleId", "")).strip()
                    art_url = str(item.get("url") or item.get("link") or "").strip()
                    if not art_url and office_id and article_id:
                        art_url = f"https://n.news.naver.com/mnews/article/{office_id}/{article_id}"

                    seen.add(clean_title)
                    news_list.append({
                        "date": dt_fmt,
                        "title": clean_title,
                        "source": str(item.get("officeName") or item.get("oidName") or "네이버뉴스"),
                        "url": art_url,
                    })
                    if len(news_list) >= limit:
                        break
                if len(news_list) >= limit:
                    break
            if not news_list:
                print(f"  [뉴스 1차] {ticker} 응답 200이나 파싱 결과 0건")
    except Exception as e:
        print(f"  [뉴스 1차 실패] {ticker}: {e}")

    if news_list:
        print(f"  [뉴스 완료] {ticker}: {len(news_list)}건 (모바일API)")
        return news_list

    # [2차] 네이버 금융 PC 종목뉴스 iframe HTML 파싱 (CP949/UTF-8 안전 디코딩 + 행 단위 파싱)
    pc_urls = [
        f"https://finance.naver.com/item/news_news.naver?code={ticker}&page=1&sm=title_entity_id.basic&clusterId=",
        f"https://finance.naver.com/item/news_news.naver?code={ticker}&page=1",
    ]
    for pc_url in pc_urls:
        try:
            resp = requests.get(
                pc_url,
                headers={**BASE_HEADERS, "Referer": f"https://finance.naver.com/item/news.naver?code={ticker}"},
                timeout=10,
            )
            if resp.status_code != 200:
                print(f"  [뉴스 2차] {ticker} HTTP {resp.status_code}")
                continue
            html_text = decode_naver_html(resp)
            news_list = parse_pc_news_html(html_text, limit=limit)
            if news_list:
                print(f"  [뉴스 완료] {ticker}: {len(news_list)}건 (PC뉴스)")
                return news_list
        except Exception as e:
            print(f"  [뉴스 2차 실패] {ticker}: {e}")

    # [3차] Google News RSS 폴백 (좁은 검색어 → 넓은 검색어 순)
    queries = []
    if stock_name:
        queries.append(f"{stock_name} 주가 OR 실적 OR 공시")
        queries.append(stock_name)
    else:
        queries.append(ticker)

    for raw_q in queries:
        try:
            q = urllib.parse.quote(raw_q)
            rss_url = f"https://news.google.com/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"
            resp = requests.get(rss_url, headers=BASE_HEADERS, timeout=10)
            if resp.status_code != 200:
                print(f"  [뉴스 3차] {ticker} HTTP {resp.status_code} (q={raw_q})")
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:limit]:
                title_el = item.find("title")
                pub_el = item.find("pubDate")
                link_el = item.find("link")
                source_el = item.find("source")
                title = strip_html(title_el.text) if title_el is not None and title_el.text else ""
                pub_str = ""
                if pub_el is not None and pub_el.text:
                    try:
                        dt = email.utils.parsedate_to_datetime(pub_el.text.strip())
                        pub_str = dt.strftime("%Y-%m-%d")
                    except Exception:
                        pub_str = pub_el.text.strip()[:16]
                if title:
                    news_list.append({
                        "date": pub_str,
                        "title": title,
                        "source": strip_html(source_el.text) if source_el is not None and source_el.text else "Google News",
                        "url": link_el.text.strip() if link_el is not None and link_el.text else "",
                    })
            if news_list:
                print(f"  [뉴스 완료] {ticker}: {len(news_list)}건 (GoogleRSS)")
                return news_list
        except Exception as e:
            print(f"  [뉴스 3차 실패] {ticker} (q={raw_q}): {e}")

    print(f"  [뉴스 실패] {ticker}: 모든 경로에서 0건")
    return news_list


def fetch_stock_fundamentals(ticker: str) -> dict:
    """
    시가총액, PER, PBR, 최근 영업이익(및 ROE)을 4단계 폴백으로 수집합니다:
    1) m.stock integration API  2) m.stock finance/annual|quarter API
    3) api.finance.naver.com itemSummary JSON  4) PC finance.naver.com main.naver HTML(cop_analysis 포함)
    """
    result = {
        "market_cap": "N/A",
        "per": "N/A",
        "pbr": "N/A",
        "operating_income": "N/A",
        "roe": "N/A",
        "summary": "재무 정보 조회 불가",
    }
    sources_used = []
    referer = f"https://m.stock.naver.com/domestic/stock/{ticker}/total"

    # [1차-A] integration API에서 시가총액, PER, PBR (+ 내장 financeInfo) 추출
    try:
        url = f"https://m.stock.naver.com/api/stock/{ticker}/integration"
        resp = requests.get(url, headers=naver_headers(referer), timeout=10)
        if resp.status_code != 200:
            print(f"  [재무 integration] {ticker} HTTP {resp.status_code}")
        else:
            data = resp.json()
            cns_per = "N/A"
            matched_any = False
            for info in (data.get("totalInfos") or []):
                if not isinstance(info, dict):
                    continue
                code = str(info.get("code", "")).lower()
                key = strip_html(info.get("key", ""))
                val = strip_html(info.get("value", ""))
                if val in ("", "-", "N/A", "None"):
                    continue
                if code == "marketvalue" or key == "시가총액":
                    result["market_cap"] = val
                    matched_any = True
                elif code == "per" or key == "PER":
                    result["per"] = val
                    matched_any = True
                elif code == "cnsper" or "추정PER" in key:
                    cns_per = f"{val}(추정)"
                elif code == "pbr" or key == "PBR":
                    result["pbr"] = val
                    matched_any = True
                elif code == "roe" or key.upper() == "ROE":
                    result["roe"] = val
            if result["per"] == "N/A" and cns_per != "N/A":
                result["per"] = cns_per
            if isinstance(data.get("financeInfo"), dict):
                op, roe = extract_operating_income_from_finance_info(data["financeInfo"])
                if op != "N/A":
                    result["operating_income"] = op
                    matched_any = True
                if result["roe"] == "N/A" and roe != "N/A":
                    result["roe"] = roe
            if matched_any:
                sources_used.append("integration")
    except Exception as e:
        print(f"  [재무 integration 실패] {ticker}: {e}")

    # [1차-B] 연간/분기 실적 전용 엔드포인트에서 영업이익/ROE 추출
    for period_type in ("annual", "quarter"):
        if result["operating_income"] != "N/A":
            break
        try:
            f_url = f"https://m.stock.naver.com/api/stock/{ticker}/finance/{period_type}"
            resp = requests.get(f_url, headers=naver_headers(referer), timeout=10)
            if resp.status_code != 200:
                print(f"  [재무 {period_type}] {ticker} HTTP {resp.status_code}")
                continue
            f_data = resp.json()
            op, roe = extract_operating_income_from_finance_info(f_data.get("financeInfo") or {})
            if op != "N/A":
                result["operating_income"] = op
                sources_used.append(f"finance/{period_type}")
            if result["roe"] == "N/A" and roe != "N/A":
                result["roe"] = roe
        except Exception as e:
            print(f"  [재무 {period_type} 실패] {ticker}: {e}")

    # [2차 폴백] api.finance.naver.com itemSummary JSON (시총/PER/PBR 누락 시)
    if any(result[k] == "N/A" for k in ("market_cap", "per", "pbr")):
        try:
            s_url = f"https://api.finance.naver.com/service/itemSummary.naver?itemcode={ticker}"
            resp = requests.get(
                s_url,
                headers={**BASE_HEADERS, "Referer": f"https://finance.naver.com/item/main.naver?code={ticker}"},
                timeout=10,
            )
            if resp.status_code != 200:
                print(f"  [재무 itemSummary] {ticker} HTTP {resp.status_code}")
            else:
                s_data = resp.json()
                matched_s = False
                if result["market_cap"] == "N/A" and s_data.get("marketSum") is not None:
                    cap_fmt = format_market_cap_from_million(s_data.get("marketSum"))
                    if cap_fmt != "N/A":
                        result["market_cap"] = cap_fmt
                        matched_s = True
                if result["per"] == "N/A" and s_data.get("per") not in (None, "", 0, "0"):
                    result["per"] = f"{s_data['per']}배"
                    matched_s = True
                if result["pbr"] == "N/A" and s_data.get("pbr") not in (None, "", 0, "0"):
                    result["pbr"] = f"{s_data['pbr']}배"
                    matched_s = True
                if matched_s:
                    sources_used.append("itemSummary")
        except Exception as e:
            print(f"  [재무 itemSummary 실패] {ticker}: {e}")

    # [3차 폴백] PC 네이버 금융 main.naver HTML (하나라도 N/A면 실행 — 영업이익/ROE 포함)
    if any(result[k] == "N/A" for k in ("market_cap", "per", "pbr", "operating_income")):
        try:
            pc_url = f"https://finance.naver.com/item/main.naver?code={ticker}"
            resp = requests.get(
                pc_url,
                headers={**BASE_HEADERS, "Referer": "https://finance.naver.com/"},
                timeout=10,
            )
            if resp.status_code != 200:
                print(f"  [재무 PC] {ticker} HTTP {resp.status_code}")
            else:
                text = decode_naver_html(resp)
                matched_pc = False
                if result["market_cap"] == "N/A":
                    m_cap = re.search(r'<em id="_market_sum"[^>]*>(.*?)</em>', text, re.DOTALL)
                    if m_cap:
                        cap_txt = strip_html(m_cap.group(1))
                        if cap_txt and cap_txt != "-":
                            result["market_cap"] = f"{cap_txt}억" if "조" not in cap_txt and "억" not in cap_txt else cap_txt
                            matched_pc = True
                if result["per"] == "N/A":
                    m_per = re.search(r'<em id="_per"[^>]*>(.*?)</em>', text, re.DOTALL)
                    if m_per:
                        per_txt = strip_html(m_per.group(1))
                        if per_txt and per_txt != "-":
                            result["per"] = f"{per_txt}배" if "배" not in per_txt else per_txt
                            matched_pc = True
                if result["pbr"] == "N/A":
                    m_pbr = re.search(r'<em id="_pbr"[^>]*>(.*?)</em>', text, re.DOTALL)
                    if m_pbr:
                        pbr_txt = strip_html(m_pbr.group(1))
                        if pbr_txt and pbr_txt != "-":
                            result["pbr"] = f"{pbr_txt}배" if "배" not in pbr_txt else pbr_txt
                            matched_pc = True
                if result["operating_income"] == "N/A" or result["roe"] == "N/A":
                    op, roe = parse_pc_cop_analysis(text)
                    if result["operating_income"] == "N/A" and op != "N/A":
                        result["operating_income"] = op
                        matched_pc = True
                    if result["roe"] == "N/A" and roe != "N/A":
                        result["roe"] = roe
                if matched_pc:
                    sources_used.append("pc_html")
        except Exception as e:
            print(f"  [재무 PC 실패] {ticker}: {e}")

    has_any = any(result[k] != "N/A" for k in ("market_cap", "per", "pbr", "operating_income"))
    if has_any:
        roe_part = f" | ROE {result['roe']}" if result["roe"] != "N/A" else ""
        result["summary"] = (
            f"시총 {result['market_cap']} | PER {result['per']} | PBR {result['pbr']}{roe_part} | "
            f"영업이익({result['operating_income']})"
        )
        print(f"  [재무 완료] {ticker}: {result['summary']} ({', '.join(sources_used)})")
    else:
        result["summary"] = "재무 정보 조회 불가"
        print(f"  [재무 실패] {ticker}: 모든 경로에서 조회 불가")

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

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std(ddof=0)
    df["MA20"] = ma20
    df["BB_upper"] = ma20 + (std20 * 2)
    df["BB_lower"] = ma20 - (std20 * 2)

    df["MA60"] = close.rolling(60).mean()
    df["MA120"] = close.rolling(120).mean()

    vol_ma20 = vol.rolling(20).mean().replace(0, float("nan"))
    df["VOL_RATIO_20"] = vol / vol_ma20

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))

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
# 4. AI 분석 (503 자동 재시도 + 예비 모델 폴백 + 2분류 JSON 출력)
# ---------------------------------------------------------
STRATEGY_LABELS = {
    "short_swing": "⚡ 단기 스윙 (5~10일)",
    "mid_hold": "🛡️ 중기 보유 (1개월+)",
    "avoid": "⛔ 진입금지",
}


def call_gemini_with_retry(client, prompt: str, max_retries_per_model: int = 3) -> tuple[str, str]:
    """
    503 UNAVAILABLE / 429 일시적 과부하 시 지수 백오프 + 랜덤 지터로 재시도하고,
    그래도 실패하면 다음 예비 모델로 자동 전환합니다.
    """
    last_error = None
    for model_name in MODEL_CANDIDATES:
        for attempt in range(1, max_retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )
                return (response.text or "").strip(), model_name
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    print(f"  [AI] {model_name} 미지원(404) → 다음 모델로 전환")
                    break
                if any(k in err_str for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "OVERLOADED")):
                    wait_sec = (2 ** attempt) + random.uniform(0.5, 2.0)
                    print(f"  [AI] {model_name} 일시 과부하({attempt}/{max_retries_per_model}) → {wait_sec:.1f}초 후 재시도")
                    time.sleep(wait_sec)
                    continue
                print(f"  [AI] {model_name} 오류: {e}")
                break
    raise RuntimeError(f"모든 AI 모델 호출 실패: {last_error}")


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
        "strategy_label": STRATEGY_LABELS["avoid"],
        "grade": "관망",
        "score": 50,
        "downside_risk_5d": "보통",
        "bad_news_flag": False,
        "mid_term_trend": row_data.get("이평선배열", "분석 불가"),
        "fundamental_check": fundamentals.get("summary", "확인 필요"),
        "swing_target_period": "관망",
        "risks": ["AI 분석 일시 오류로 수동 확인 필요"],
        "reason": "AI 분석 결과를 정상적으로 불러오지 못했습니다.",
        "model_used": "",
    }

    try:
        raw_text, used_model = call_gemini_with_retry(client, prompt)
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
            "model_used": used_model,
        }

        risks_str = " / ".join(structured["risks"])
        readable = (
            f"1. 전략 분류: {structured['strategy_label']} | 판단 등급: {structured['grade']} ({structured['score']}점) [{used_model}]\n"
            f"2. 5일 하방리스크: {structured['downside_risk_5d']} | 악재감지: {'있음⚠️' if structured['bad_news_flag'] else '없음'} | 권장보유: {structured['swing_target_period']}\n"
            f"3. 핵심 근거: {structured['reason']}\n"
            f"4. 리스크(자기반박): {risks_str}"
        )
        return structured, readable

    except Exception as e:
        fallback_struct["reason"] = f"AI 분석 오류: {e}"
        return fallback_struct, f"AI 분석 오류: {e}"


# ---------------------------------------------------------
# 5. 히스토리(history/YYYY-MM-DD.json & index.json) 저장
# ---------------------------------------------------------
def save_results_with_history(base_dir: str, today_str: str, payload: dict):
    """최신 screener_results.json과 날짜별 history/YYYY-MM-DD.json, history/index.json을 저장합니다."""
    latest_path = os.path.join(base_dir, "screener_results.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    history_dir = os.path.join(base_dir, "history")
    os.makedirs(history_dir, exist_ok=True)
    dated_path = os.path.join(history_dir, f"{today_str}.json")
    with open(dated_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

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
    print(f"조건1 양봉 필수: {C1_REQUIRE_BULLISH_CANDLE} | 최소 거래대금: {MIN_TRADING_VALUE // 100_000_000}억 원")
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
    fund_ok = 0
    news_ok = 0
    for idx, (ticker, r) in enumerate(matched_map.items(), 1):
        print(f"\n[{idx}/{len(matched_map)}] {r['종목명']}({ticker}) 상세 수집 중...")
        supply_summary, supply_detail = fetch_investor_supply(ticker, days=20)
        fundamentals = fetch_stock_fundamentals(ticker)
        news_list = fetch_stock_news(ticker, stock_name=r["종목명"], limit=7)

        if fundamentals.get("summary") != "재무 정보 조회 불가":
            fund_ok += 1
        if news_list:
            news_ok += 1

        if use_ai and client:
            ai_struct, ai_text = analyze_with_ai(
                client, r, supply_summary, fundamentals, news_list, market_context
            )
            time.sleep(1.0)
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
                "model_used": "",
            }
            ai_text = "GEMINI_API_KEY 미설정"

        print(
            f"  → AI: {ai_struct['strategy_label']} {ai_struct['grade']}({ai_struct['score']}점) "
            f"| 모델: {ai_struct.get('model_used') or 'N/A'}"
        )

        export_items.append({
            **r,
            "수급요약": supply_summary,
            "수급상세": supply_detail,
            "재무요약": fundamentals,
            "최근뉴스": news_list,
            "AI분석_구조화": ai_struct,
            "AI분석": ai_text,
        })

    export_items.sort(key=lambda x: x.get("AI분석_구조화", {}).get("score", 0), reverse=True)
    print(f"\n수집 요약 | 재무 확보: {fund_ok}/{len(export_items)}종목 | 뉴스 확보: {news_ok}/{len(export_items)}종목")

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
