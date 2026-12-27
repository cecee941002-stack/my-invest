import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import requests
import yfinance as yf

KST = timezone(timedelta(hours=9))
DATA_FILE = "qld_data.json"
MAX_AI_CALLS_PER_RUN = 8


def load_existing_data():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def fetch_news_headlines(year, month):
    """해당 연/월의 나스닥100·QLD 관련 주요 영문 헤드라인 수집"""
    try:
        start_str = f"{year}-{month:02d}-01"
        if month == 12:
            end_str = f"{year + 1}-01-01"
        else:
            end_str = f"{year}-{month + 1:02d}-01"
        q = f"Nasdaq 100 OR tech stocks market after:{start_str} before:{end_str}"
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-US&gl=US&ceid=US:en"
        res = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if res.status_code != 200:
            return []
        root = ET.fromstring(res.text)
        titles = []
        for item in root.findall(".//item/title")[:6]:
            if item.text:
                titles.append(item.text.strip())
        return titles
    except Exception:
        return []


def find_available_models(api_key):
    """현재 API 키에서 호출 가능한 최신 Gemini Flash 모델 목록 자동 탐색"""
    candidates = []
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        res = requests.get(url, timeout=15)
        if res.status_code == 200:
            for m in res.json().get("models", []):
                name = m.get("name", "")
                methods = m.get("supportedGenerationMethods", [])
                lower = name.lower()
                if "generateContent" in methods and "gemini" in lower:
                    if any(x in lower for x in ["embedding", "imagen", "tts", "audio", "vision", "aqa", "1.0", "1.5"]):
                        continue
                    candidates.append(name)
        else:
            print(f"Model list fetch failed: {res.status_code} {res.text[:160]}")
    except Exception as e:
        print(f"Model list fetch error: {e}")

    def score(name):
        n = name.lower()
        s = 0
        if "flash" in n:
            s += 100
        if "lite" in n:
            s += 20
        if "preview" in n or "exp" in n:
            s -= 10
        for ver, pts in [("4.", 40), ("3.5", 35), ("3.0", 30), ("3-", 30), ("2.5", 25), ("2.0", 20)]:
            if ver in n:
                s += pts
                break
        return s

    candidates.sort(key=score, reverse=True)

    fallbacks = [
        "models/gemini-2.5-flash-lite",
        "models/gemini-2.5-flash",
        "models/gemini-2.0-flash",
        "models/gemini-flash-latest",
    ]
    for fb in fallbacks:
        if fb not in candidates:
            candidates.append(fb)
    return candidates


def extract_json_payload(text):
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def generate_ai_summary(api_key, model_candidates, year, month, ret_pct, is_ongoing):
    """Gemini API로 월별 상승/하락 원인 및 키워드 요약 생성"""
    if not api_key or not model_candidates:
        return None, None

    headlines = fetch_news_headlines(year, month)
    headlines_text = "\n".join(f"- {t}" for t in headlines) if headlines else "별도 헤드라인 없음"
    direction = "상승" if ret_pct >= 0 else "하락"
    status_note = "현재 진행 중인 달입니다." if is_ongoing else "마감된 달입니다."

    prompt = f"""
당신은 미국 주식(나스닥100 2배 레버리지 ETF, QLD) 전문 애널리스트입니다.
{year}년 {month}월 QLD는 {ret_pct:+.1f}% {direction}했습니다. ({status_note})

참고 뉴스 헤드라인:
{headlines_text}

아래 JSON 형식으로만 정확히 한국어 응답을 작성하세요.
{{
  "tags": ["#핵심키워드1", "#핵심키워드2", "#핵심키워드3"],
  "summary": "해당 월의 상승 또는 하락 핵심 배경을 투자자가 이해하기 쉽게 2문장으로 간결하게 요약"
}}
""".strip()

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.3,
        },
    }

    for model_name in model_candidates[:6]:
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={api_key}"
        try:
            res = requests.post(url, json=payload, timeout=25)
            if res.status_code != 200:
                print(f"Gemini API error ({model_name}, {year}-{month}): {res.status_code} {res.text[:160]}")
                continue
            data = res.json()
            parts = data["candidates"][0]["content"]["parts"]
            text = ""
            for part in parts:
                if not part.get("thought") and "text" in part:
                    text = part["text"]
            if not text and parts:
                text = parts[-1].get("text", "")
            parsed = extract_json_payload(text)
            tags = parsed.get("tags", [])[:3]
            summary = parsed.get("summary", "").strip()
            if summary:
                return {"tags": tags, "summary": summary}, model_name
        except Exception as e:
            print(f"AI summary parse error ({model_name}, {year}-{month}): {e}")
    return None, None


def downsample_rows(rows, max_points):
    """기간 내 시작·끝·최고·최저점을 유지하면서 경량 샘플링"""
    n = len(rows)
    if n <= max_points:
        return [[r[1], r[2], r[3]] for r in rows]
    keep = {0, n - 1}
    keep.add(min(range(n), key=lambda i: rows[i][2]))
    keep.add(max(range(n), key=lambda i: rows[i][2]))
    step = (n - 1) / (max_points - 1)
    for k in range(max_points):
        keep.add(min(n - 1, round(k * step)))
    return [[rows[i][1], rows[i][2], rows[i][3]] for i in sorted(keep)]


def build_chart_data(qld_df, latest_date):
    """QLD와 QQQ 기간별 차트 시계열(1주·3달·1년·5년·전체) 생성"""
    qqq_map = {}
    try:
        qqq = yf.Ticker("QQQ").history(period="max", auto_adjust=True)
        if not qqq.empty:
            qqq.index = qqq.index.tz_localize(None)
            qqq = qqq.dropna(subset=["Close"])
            for dt, val in qqq["Close"].items():
                qqq_map[dt.strftime("%Y-%m-%d")] = round(float(val), 2)
    except Exception as e:
        print(f"QQQ fetch warning: {e}")

    daily_rows = []
    last_qqq = None
    for dt, val in qld_df["Close"].items():
        ds = dt.strftime("%Y-%m-%d")
        q_val = qqq_map.get(ds)
        if q_val is not None:
            last_qqq = q_val
        daily_rows.append((dt, ds, round(float(val), 2), last_qqq))

    rows_1w = daily_rows[-6:]
    rows_3m = [r for r in daily_rows if r[0] >= latest_date - timedelta(days=92)]
    rows_1y = [r for r in daily_rows if r[0] >= latest_date - timedelta(days=366)]
    rows_5y = [r for r in daily_rows if r[0] >= latest_date - timedelta(days=365 * 5 + 2)]

    return {
        "1w": downsample_rows(rows_1w, 10),
        "3m": downsample_rows(rows_3m, 100),
        "1y": downsample_rows(rows_1y, 260),
        "5y": downsample_rows(rows_5y, 180),
        "all": downsample_rows(daily_rows, 200),
    }


def main():
    existing = load_existing_data()
    existing_monthly = existing.get("monthly_data", {})

    # 1. QLD 전체 역사 데이터 수집 (2006.06 ~ 현재)
    qld = yf.Ticker("QLD").history(period="max", auto_adjust=True)
    if qld.empty:
        raise RuntimeError("QLD 데이터를 불러오지 못했습니다.")
    qld.index = qld.index.tz_localize(None)
    qld = qld.dropna(subset=["Close"])

    # 2. 원/달러 환율 수집
    fx_hist = yf.Ticker("KRW=X").history(period="5d")
    if not fx_hist.empty:
        fx_rate = round(float(fx_hist["Close"].dropna().iloc[-1]), 1)
    else:
        fx_rate = existing.get("fx_rate", 1400.0)

    # 3. 기본 지표 계산
    latest_date = qld.index[-1]
    latest_price = round(float(qld["Close"].iloc[-1]), 2)
    prev_close = round(float(qld["Close"].iloc[-2]), 2) if len(qld) > 1 else latest_price
    change = round(latest_price - prev_close, 2)
    change_pct = round((change / prev_close) * 100, 2) if prev_close else 0.0

    ath_idx = qld["Close"].idxmax()
    ath_price = round(float(qld["Close"].loc[ath_idx]), 2)
    ath_date = ath_idx.strftime("%Y-%m-%d")
    drawdown_from_ath = round(((latest_price - ath_price) / ath_price) * 100, 2)

    first_date = qld.index[0]
    first_price = float(qld["Close"].iloc[0])
    total_years_float = max((latest_date - first_date).days / 365.25, 0.1)
    cagr_all = round(((latest_price / first_price) ** (1 / total_years_float) - 1) * 100, 1)

    cummax_all = qld["Close"].cummax()
    all_time_mdd = round(float(((qld["Close"] - cummax_all) / cummax_all * 100).min()), 1)

    ten_years_ago = latest_date - timedelta(days=3652)
    qld_10y = qld[qld.index >= ten_years_ago]
    if len(qld_10y) > 1:
        y10_span = max((qld_10y.index[-1] - qld_10y.index[0]).days / 365.25, 0.1)
        cagr_10y = round(((float(qld_10y["Close"].iloc[-1]) / float(qld_10y["Close"].iloc[0])) ** (1 / y10_span) - 1) * 100, 1)
    else:
        cagr_10y = cagr_all

    # 4. 기간별 QLD + QQQ 차트 데이터 생성
    chart_data = build_chart_data(qld, latest_date)

    # 5. 연도별 & 월별 수익률 계산
    monthly_last = qld.groupby([qld.index.year, qld.index.month])["Close"].last()
    years = sorted(qld.index.year.unique().tolist())

    now_kst = datetime.now(KST)
    curr_y, curr_m = latest_date.year, latest_date.month

    annual_returns = []
    monthly_data = {}
    positive_years = 0

    prev_month_close = None
    ai_targets = []

    for y in years:
        y_df = qld[qld.index.year == y]
        prev_df = qld[qld.index.year < y]
        y_start = float(prev_df["Close"].iloc[-1]) if not prev_df.empty else float(y_df["Close"].iloc[0])
        y_end = float(y_df["Close"].iloc[-1])
        y_ret = round(((y_end / y_start) - 1) * 100, 1)
        if y_ret >= 0:
            positive_years += 1

        y_cummax = y_df["Close"].cummax()
        y_mdd = round(float(((y_df["Close"] - y_cummax) / y_cummax * 100).min()), 1)

        annual_returns.append({
            "year": int(y),
            "return_pct": y_ret,
            "mdd_pct": y_mdd,
        })

        y_key = str(y)
        old_year_months = existing_monthly.get(y_key, {}).get("months", {})
        months_dict = {}
        month_rets = []

        for m in range(1, 13):
            if (y, m) not in monthly_last.index:
                continue
            m_close = float(monthly_last.loc[(y, m)])
            if prev_month_close is None:
                m_start = float(qld[(qld.index.year == y) & (qld.index.month == m)]["Close"].iloc[0])
                m_ret = round(((m_close / m_start) - 1) * 100, 1)
            else:
                m_ret = round(((m_close / prev_month_close) - 1) * 100, 1)
            prev_month_close = m_close
            month_rets.append(m_ret)

            is_ongoing = (y == curr_y and m == curr_m and now_kst.day < 28)
            m_key = str(m)
            old_m = old_year_months.get(m_key, {})

            tags = old_m.get("tags", [])
            summary = old_m.get("summary", "")

            needs_ai = (
                y >= 2017
                and (
                    not summary
                    or (old_m.get("is_ongoing") and not is_ongoing)
                    or (is_ongoing and now_kst.weekday() == 0)
                )
            )
            if needs_ai:
                ai_targets.append((y, m, m_ret, is_ongoing))

            months_dict[m_key] = {
                "ret": m_ret,
                "tags": tags,
                "summary": summary,
                "is_ongoing": is_ongoing,
            }

        avg_month = round(sum(month_rets) / len(month_rets), 1) if month_rets else 0.0
        monthly_data[y_key] = {
            "year_return": y_ret,
            "avg_month": avg_month,
            "mdd": y_mdd,
            "months": months_dict,
        }

    # 6. AI 월별 요약 자동 채우기 (사용 가능한 모델 자동 선택)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key and ai_targets:
        model_candidates = find_available_models(api_key)
        print(f"Candidate Gemini models: {model_candidates[:5]}")
        working_model = None
        ai_targets.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for idx, (y, m, m_ret, is_ongoing) in enumerate(ai_targets[:MAX_AI_CALLS_PER_RUN]):
            if idx > 0:
                time.sleep(2)
            active_list = (
                [working_model] + [mc for mc in model_candidates if mc != working_model]
                if working_model
                else model_candidates
            )
            ai_res, used_model = generate_ai_summary(api_key, active_list, y, m, m_ret, is_ongoing)
            if ai_res:
                if not working_model and used_model:
                    working_model = used_model
                    print(f"Using Gemini model: {working_model}")
                monthly_data[str(y)]["months"][str(m)]["tags"] = ai_res["tags"]
                monthly_data[str(y)]["months"][str(m)]["summary"] = ai_res["summary"]

    output = {
        "updated_at": now_kst.strftime("%Y-%m-%d %H:%M KST"),
        "latest_trade_date": latest_date.strftime("%Y-%m-%d"),
        "price": latest_price,
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "ath": ath_price,
        "ath_date": ath_date,
        "drawdown_from_ath": drawdown_from_ath,
        "fx_rate": fx_rate,
        "cagr_all": cagr_all,
        "cagr_10y": cagr_10y,
        "all_time_mdd": all_time_mdd,
        "years_count": round(total_years_float, 1),
        "positive_years": positive_years,
        "total_years": len(years),
        "chart_data": chart_data,
        "annual_returns": annual_returns,
        "monthly_data": monthly_data,
    }

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Updated {DATA_FILE} successfully (QLD=${latest_price}, FX={fx_rate})")


if __name__ == "__main__":
    main()
