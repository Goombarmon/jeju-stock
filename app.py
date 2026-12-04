import streamlit as st
import streamlit.components.v1 as components
import FinanceDataReader as fdr
import pandas as pd
import numpy as np
import requests
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote
from email.utils import parsedate_to_datetime
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="한·미 주식 AI 장 마감 예측기", layout="centered")

# Streamlit 프래그먼트 전환 시 남는 반투명 잔상(stale) DOM 강제 숨김
st.markdown(
    """
    <style>
    div[data-stale="true"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

KST = ZoneInfo('Asia/Seoul')
ET = ZoneInfo('America/New_York')

POS_WORDS = [
    '수주', '최대 실적', '최대실적', '호실적', '급등', '상승', '신고가', '공급계약',
    '흑자', '성장', '돌파', '강세', '기대', '상향', '수혜', '개발', '양산', '특허', '상한가',
    '계약', '승인', '협력', '파트너십', '호조', '반등', '매수', '확대',
    'surge', 'beat', 'record', 'rally', 'upgrade', 'growth', 'partnership', 'bullish',
    'soar', 'jump', 'gain', 'deal', 'contract', 'launch', 'approve', 'buy', 'quantum', 'win'
]
NEG_WORDS = [
    '적자', '하락', '급락', '약세', '우려', '유상증자', '전환사채', '피크아웃',
    '둔화', '축소', '하향', '소송', '제재', '이탈', '손실', '부진', '매도', '하한가',
    '적자전환', '감소', '악화', '취소', '지연', '조사', '과징금',
    'drop', 'miss', 'plunge', 'downgrade', 'lawsuit', 'offering', 'bearish', 'slump',
    'fall', 'decline', 'cut', 'loss', 'warn', 'delay', 'investigation', 'sell', 'dilution'
]

SCAN_KRX_UNIVERSE = {
    "삼성전자": "005930", "SK하이닉스": "000660", "LG에너지솔루션": "373220",
    "삼성바이오로직스": "207940", "현대차": "005380", "기아": "000270",
    "셀트리온": "068270", "KB금융": "105560", "신한지주": "055550",
    "하나금융지주": "086790", "메리츠금융지주": "138040", "삼성물산": "028260",
    "NAVER": "035420", "카카오": "035720", "POSCO홀딩스": "005490",
    "포스코퓨처엠": "003670", "삼성SDI": "006400", "LG화학": "051910",
    "현대모비스": "012330", "한화에어로스페이스": "012450", "현대로템": "064350",
    "LIG넥스원": "079550", "한국항공우주": "047810", "한화시스템": "272210",
    "HD현대중공업": "329180", "한화오션": "042660", "HD한국조선해양": "009540",
    "두산에너빌리티": "034020", "HD현대일렉트릭": "267260", "효성중공업": "298040",
    "LS ELECTRIC": "010120", "알테오젠": "196170", "에코프로비엠": "247540",
    "에코프로": "086520", "HLB": "028300", "리가켐바이오": "141080",
    "삼천당제약": "000250", "유한양행": "000100", "한미약품": "128940",
    "한미반도체": "042700", "리노공업": "058470", "이수페타시스": "007660",
    "제주반도체": "080220", "테크윙": "089030", "HPSP": "403870",
    "주성엔지니어링": "036930", "가온칩스": "399720", "하나마이크론": "067310",
    "삼성전기": "009150", "LG이노텍": "011070", "LG전자": "066570",
    "크래프톤": "259960", "하이브": "352820", "대한항공": "003490",
    "HMM": "011200", "고려아연": "010130", "아모레퍼시픽": "090430",
    "삼양식품": "003230", "한컴위드": "054920", "레인보우로보틱스": "277810"
}

SCAN_US_UNIVERSE = {
    "NVIDIA": "NVDA", "Apple": "AAPL", "Microsoft": "MSFT", "Amazon": "AMZN",
    "Alphabet": "GOOGL", "Meta": "META", "Tesla": "TSLA", "Broadcom": "AVGO",
    "AMD": "AMD", "TSMC": "TSM", "Micron": "MU", "Qualcomm": "QCOM",
    "ARM": "ARM", "ASML": "ASML", "Intel": "INTC", "Applied Materials": "AMAT",
    "Lam Research": "LRCX", "Super Micro": "SMCI", "Palantir": "PLTR", "Oracle": "ORCL",
    "Salesforce": "CRM", "ServiceNow": "NOW", "Snowflake": "SNOW", "Datadog": "DDOG",
    "CrowdStrike": "CRWD", "Palo Alto Networks": "PANW", "Cloudflare": "NET", "Zscaler": "ZS",
    "Netflix": "NFLX", "Coinbase": "COIN", "MicroStrategy": "MSTR", "Robinhood": "HOOD",
    "IonQ": "IONQ", "Rigetti": "RGTI", "D-Wave Quantum": "QBTS", "SEALSQ": "LAES",
    "Rocket Lab": "RKLB", "AST SpaceMobile": "ASTS", "Intuitive Machines": "LUNR", "Joby Aviation": "JOBY",
    "GE Vernova": "GEV", "Vistra": "VST", "Constellation Energy": "CEG", "Oklo": "OKLO",
    "NuScale Power": "SMR", "Eli Lilly": "LLY", "Novo Nordisk": "NVO", "UnitedHealth": "UNH",
    "JPMorgan": "JPM", "Bank of America": "BAC", "Visa": "V", "Mastercard": "MA",
    "Walmart": "WMT", "Costco": "COST", "Exxon Mobil": "XOM", "Chevron": "CVX",
    "SOXL (반도체3배)": "SOXL", "TQQQ (나스닥3배)": "TQQQ", "QQQ (나스닥100)": "QQQ", "SPY (S&P500)": "SPY"
}

@st.cache_data(ttl=86400)
def load_krx_list():
    try:
        krx = fdr.StockListing('KRX')
        krx = krx[krx['Code'].str.len() == 6].copy()
        krx['label'] = krx['Name'] + " (" + krx['Code'] + ")"
        return dict(zip(krx['label'], krx['Code']))
    except Exception:
        return {f"{k} ({v})": v for k, v in SCAN_KRX_UNIVERSE.items()}

@st.cache_data(ttl=86400)
def load_us_list():
    base_us = {
        "NVIDIA 엔비디아 (NVDA)": "NVDA",
        "Apple 애플 (AAPL)": "AAPL",
        "Tesla 테슬라 (TSLA)": "TSLA",
        "Microsoft 마이크로소프트 (MSFT)": "MSFT",
        "Amazon 아마존 (AMZN)": "AMZN",
        "Alphabet 구글 (GOOGL)": "GOOGL",
        "Meta 메타 (META)": "META",
        "AMD (AMD)": "AMD",
        "Broadcom 브로드컴 (AVGO)": "AVGO",
        "TSMC (TSM)": "TSM",
        "Micron 마이크론 (MU)": "MU",
        "Palantir 팔란티어 (PLTR)": "PLTR",
        "IonQ 아이온큐 (IONQ)": "IONQ",
        "SEALSQ 실스크 (LAES)": "LAES",
        "SOXL 반도체 3배 ETF (SOXL)": "SOXL",
        "TQQQ 나스닥 3배 ETF (TQQQ)": "TQQQ",
        "QQQ 나스닥100 ETF (QQQ)": "QQQ",
        "SPY S&P500 ETF (SPY)": "SPY",
    }
    try:
        sp500 = fdr.StockListing('S&P500')
        for _, row in sp500.iterrows():
            sym = str(row.get('Symbol', '')).strip()
            name = str(row.get('Name', '')).strip()
            if sym and not any(v == sym for v in base_us.values()):
                base_us[f"{name} ({sym})"] = sym
    except Exception:
        pass
    return base_us

def parse_float_safe(val, default=0.0):
    if val is None:
        return default
    try:
        return float(str(val).replace(',', '').strip())
    except ValueError:
        return default

def fetch_ohlcv_history(ticker, is_us=False, start_date='2023-01-01'):
    """FinanceDataReader 우선 조회 후 실패 시 네이버/야후 차트 API로 자동 폴백"""
    try:
        df = fdr.DataReader(ticker, start_date)[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        df = df[df['Close'] > 0]
        if len(df) >= 80:
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            return df[~df.index.duplicated(keep='last')].sort_index()
    except Exception:
        pass

    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    if not is_us:
        try:
            url = f"https://fchart.stock.naver.com/sise.nhn?symbol={ticker}&timeframe=day&count=850&requestType=0"
            res = requests.get(url, headers=headers, timeout=5)
            if res.status_code == 200:
                root = ET.fromstring(res.content)
                rows = []
                for item in root.findall('.//item'):
                    parts = item.attrib.get('data', '').split('|')
                    if len(parts) >= 6:
                        dt = pd.to_datetime(parts[0], format='%Y%m%d', errors='coerce')
                        c = parse_float_safe(parts[4])
                        if pd.notna(dt) and c > 0:
                            rows.append({
                                'Date': dt,
                                'Open': parse_float_safe(parts[1], c) or c,
                                'High': parse_float_safe(parts[2], c) or c,
                                'Low': parse_float_safe(parts[3], c) or c,
                                'Close': c,
                                'Volume': parse_float_safe(parts[5], 0)
                            })
                if len(rows) >= 80:
                    df = pd.DataFrame(rows).set_index('Date').sort_index()
                    return df[~df.index.duplicated(keep='last')]
        except Exception:
            pass
    else:
        for host in ['query2.finance.yahoo.com', 'query1.finance.yahoo.com']:
            try:
                url = f"https://{host}/v8/finance/chart/{quote(ticker)}?range=3y&interval=1d"
                res = requests.get(url, headers=headers, timeout=5)
                if res.status_code == 200:
                    result = res.json().get('chart', {}).get('result')
                    if result:
                        ts_list = result[0].get('timestamp') or []
                        q = (result[0].get('indicators', {}).get('quote') or [{}])[0]
                        opens = q.get('open') or []
                        highs = q.get('high') or []
                        lows = q.get('low') or []
                        closes = q.get('close') or []
                        vols = q.get('volume') or []
                        rows = []
                        for i, ts in enumerate(ts_list):
                            c = closes[i] if i < len(closes) else None
                            if c is not None and c > 0:
                                dt = pd.Timestamp(ts, unit='s', tz='UTC').tz_convert(ET).tz_localize(None).normalize()
                                rows.append({
                                    'Date': dt,
                                    'Open': float(opens[i]) if (i < len(opens) and opens[i]) else float(c),
                                    'High': float(highs[i]) if (i < len(highs) and highs[i]) else float(c),
                                    'Low': float(lows[i]) if (i < len(lows) and lows[i]) else float(c),
                                    'Close': float(c),
                                    'Volume': float(vols[i]) if (i < len(vols) and vols[i]) else 0.0
                                })
                        if len(rows) >= 80:
                            df = pd.DataFrame(rows).set_index('Date').sort_index()
                            return df[~df.index.duplicated(keep='last')]
            except Exception:
                continue

    return None

@st.cache_data(ttl=120)
def get_realtime_usdkrw():
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    try:
        url = "https://api.stock.naver.com/marketindex/exchange/FX_USDKRW"
        res = requests.get(url, headers=headers, timeout=3)
        if res.status_code == 200:
            data = res.json()
            info = data.get('exchangeInfo') or data
            rate = parse_float_safe(info.get('calcPrice') or info.get('closePrice'))
            if rate > 500:
                return rate
    except Exception:
        pass

    try:
        res = requests.get("https://open.er-api.com/v6/latest/USD", timeout=3)
        if res.status_code == 200:
            rate = parse_float_safe(res.json().get('rates', {}).get('KRW'))
            if rate > 500:
                return rate
    except Exception:
        pass

    try:
        url = "https://query2.finance.yahoo.com/v8/finance/chart/KRW=X?interval=1m&range=1d"
        res = requests.get(url, headers=headers, timeout=3)
        if res.status_code == 200:
            result = res.json().get('chart', {}).get('result')
            if result:
                rate = parse_float_safe(result[0].get('meta', {}).get('regularMarketPrice'))
                if rate > 500:
                    return rate
    except Exception:
        pass

    return 1326.0

@st.cache_data(ttl=1800)
def load_macro_features(is_us=False):
    symbols = (
        {'QQQ': 'M1_Ret', 'SOXX': 'M2_Ret', '^VIX': 'M3_Ret', '^TNX': 'M4_Ret'}
        if is_us else
        {'SOXX': 'M1_Ret', 'QQQ': 'M2_Ret', 'USD/KRW': 'M3_Ret'}
    )
    macro_df = pd.DataFrame()
    for sym, col_name in symbols.items():
        try:
            m = fdr.DataReader(sym, '2023-01-01')[['Close']].copy()
            m.index = pd.to_datetime(m.index).tz_localize(None).normalize()
            m = m[~m.index.duplicated(keep='last')].sort_index()
            m[col_name] = m['Close'].pct_change(1)
            macro_df = macro_df.join(m[[col_name]], how='outer') if not macro_df.empty else m[[col_name]]
        except Exception:
            continue
    return macro_df.sort_index()

@st.cache_data(ttl=86400)
def resolve_naver_us_code(ticker):
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        url = f"https://ac.stock.naver.com/ac?q={quote(ticker)}&target=stock"
        res = requests.get(url, headers=headers, timeout=3)
        if res.status_code == 200:
            items = res.json().get('items', [])
            for item in items:
                code = str(item.get('code', ''))
                nation = str(item.get('nationCode', ''))
                if nation == 'USA' and (code == ticker or code.startswith(f"{ticker}.")):
                    return code
    except Exception:
        pass
    return f"{ticker}.O"

def classify_headline(title):
    lower_title = title.lower()
    p_cnt = sum(1 for w in POS_WORDS if w in lower_title)
    n_cnt = sum(1 for w in NEG_WORDS if w in lower_title)
    tag = "호재" if p_cnt > n_cnt else ("악재" if n_cnt > p_cnt else "중립")
    return tag, p_cnt, n_cnt

def _parse_naver_news_payload(data, default_press='네이버증권', world_code=None):
    extracted = []
    if isinstance(data, list):
        clusters = data
    elif isinstance(data, dict):
        clusters = data.get('items') or data.get('datas') or data.get('result') or []
        if isinstance(clusters, dict):
            clusters = clusters.get('items') or clusters.get('newsList') or []
    else:
        clusters = []

    for group in clusters:
        if not isinstance(group, dict):
            continue
        sub_items = group.get('items') if isinstance(group.get('items'), list) else [group]
        for it in sub_items:
            if not isinstance(it, dict):
                continue
            title = str(it.get('title') or it.get('tit') or '').strip()
            oid = str(it.get('officeId') or it.get('oid') or '')
            aid = str(it.get('articleId') or it.get('aid') or '')
            press = str(it.get('officeName') or it.get('ohnm') or default_press)
            dt_raw = str(it.get('datetime') or it.get('dt') or '')
            if len(dt_raw) >= 12 and dt_raw[:12].isdigit():
                time_str = f"{dt_raw[4:6]}-{dt_raw[6:8]} {dt_raw[8:10]}:{dt_raw[10:12]}"
            else:
                time_str = ''

            link = str(it.get('link') or it.get('url') or '').strip()
            if not link and oid and aid:
                if world_code:
                    link = f"https://m.stock.naver.com/worldstock/stock/{world_code}/news/{oid}/{aid}"
                else:
                    link = f"https://n.news.naver.com/mnews/article/{oid}/{aid}"
            if title and link:
                extracted.append({'title': title, 'press': press, 'time': time_str, 'link': link})
    return extracted

@st.cache_data(ttl=60)
def fetch_realtime_news(ticker, stock_name, is_us=False, limit=8):
    naver_headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Referer': 'https://m.stock.naver.com/'
    }
    web_headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'en-US,en;q=0.9,ko;q=0.8'
    }
    raw_items = []

    if not is_us:
        try:
            url = f"https://m.stock.naver.com/api/news/stock/{ticker}?pageSize={limit}&page=1"
            res = requests.get(url, headers=naver_headers, timeout=4)
            if res.status_code == 200:
                raw_items.extend(_parse_naver_news_payload(res.json(), default_press='네이버증권'))
        except Exception:
            pass
    else:
        naver_code = resolve_naver_us_code(ticker)
        for code in dict.fromkeys([naver_code, f"{ticker}.O", f"{ticker}.N"]):
            if len(raw_items) >= limit:
                break
            for api_url in [
                f"https://m.stock.naver.com/front-api/news/worldStock/list?reutersCode={code}&pageSize={limit}&page=1",
                f"https://api.stock.naver.com/news/integration/{code}"
            ]:
                try:
                    res = requests.get(api_url, headers=naver_headers, timeout=3)
                    if res.status_code == 200:
                        parsed = _parse_naver_news_payload(res.json(), default_press='네이버해외', world_code=code)
                        if parsed:
                            raw_items.extend(parsed)
                            break
                except Exception:
                    continue

        if len(raw_items) < limit:
            clean_company = stock_name.replace('Corp.', '').replace('Corp', '').replace('Inc.', '').replace('Inc', '').strip()
            search_queries = list(dict.fromkeys([q for q in [ticker, clean_company] if q]))
            for q_term in search_queries:
                if len(raw_items) >= limit:
                    break
                for host in ['query2.finance.yahoo.com', 'query1.finance.yahoo.com']:
                    try:
                        y_url = f"https://{host}/v1/finance/search"
                        params = {'q': q_term, 'quotesCount': 1, 'newsCount': limit}
                        res = requests.get(y_url, params=params, headers=web_headers, timeout=4)
                        if res.status_code == 200:
                            news_list = res.json().get('news', [])
                            for n in news_list:
                                title = str(n.get('title') or '').strip()
                                link = str(n.get('link') or '').strip()
                                press = str(n.get('publisher') or 'Yahoo Finance').strip()
                                pub_ts = n.get('providerPublishTime')
                                try:
                                    time_str = datetime.fromtimestamp(int(pub_ts), tz=KST).strftime('%m-%d %H:%M') if pub_ts else ''
                                except Exception:
                                    time_str = ''
                                if title and link:
                                    raw_items.append({'title': title, 'press': press, 'time': time_str, 'link': link})
                            if news_list:
                                break
                    except Exception:
                        continue

    if len(raw_items) < 3:
        try:
            q_str = f"{ticker} stock" if is_us else f"{stock_name} 주가"
            hl_param = "hl=en-US&gl=US&ceid=US:en" if is_us else "hl=ko&gl=KR&ceid=KR:ko"
            rss_url = f"https://news.google.com/rss/search?q={quote(q_str)}&{hl_param}"
            res = requests.get(rss_url, headers=web_headers, timeout=4)
            if res.status_code == 200:
                root = ET.fromstring(res.content)
                for item in root.findall('.//item')[:limit]:
                    raw_title = item.findtext('title', '').strip()
                    link = item.findtext('link', '').strip()
                    pub_raw = item.findtext('pubDate', '').strip()
                    title, press = raw_title.rsplit(' - ', 1) if ' - ' in raw_title else (raw_title, 'Google News')
                    try:
                        time_str = parsedate_to_datetime(pub_raw).astimezone(KST).strftime('%m-%d %H:%M')
                    except Exception:
                        time_str = ''
                    if title and link:
                        raw_items.append({'title': title, 'press': press, 'time': time_str, 'link': link})
        except Exception:
            pass

    seen_titles = set()
    articles = []
    pos_hits, neg_hits = 0, 0

    for item in raw_items:
        clean_t = item['title'].replace('&quot;', '"').replace('&amp;', '&').replace('&#39;', "'")
        if clean_t in seen_titles:
            continue
        seen_titles.add(clean_t)

        tag, p_cnt, n_cnt = classify_headline(clean_t)
        pos_hits += p_cnt
        neg_hits += n_cnt
        articles.append({
            'title': clean_t,
            'press': item['press'],
            'time': item['time'],
            'link': item['link'],
            'tag': tag
        })
        if len(articles) >= limit:
            break

    total_hits = pos_hits + neg_hits
    sentiment_score = (pos_hits - neg_hits) / total_hits if total_hits > 0 else 0.0
    return articles, sentiment_score, pos_hits, neg_hits

def get_realtime_krx(code, fallback_close=0):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': f'https://m.stock.naver.com/domestic/stock/{code}/total'
    }
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/basic"
        res = requests.get(url, headers=headers, timeout=2)
        if res.status_code == 200:
            data = res.json()
            now_p = int(parse_float_safe(data.get('closePrice')))
            if now_p > 0:
                open_p = int(parse_float_safe(data.get('openPrice'), now_p)) or now_p
                high_p = int(parse_float_safe(data.get('highPrice'), now_p)) or now_p
                low_p = int(parse_float_safe(data.get('lowPrice'), now_p)) or now_p
                vol = int(parse_float_safe(data.get('accumulatedTradingVolume'), 0))
                return {
                    'Name': data.get('stockName', code),
                    'Open': open_p,
                    'High': max(high_p, now_p),
                    'Low': min(low_p, now_p) if low_p > 0 else now_p,
                    'Close': now_p,
                    'Volume': vol,
                    'source': '네이버 실시간',
                    'session': '정규장'
                }
    except Exception:
        pass

    p = int(fallback_close)
    return {'Name': code, 'Open': p, 'High': p, 'Low': p, 'Close': p, 'Volume': 0, 'source': '기준 종가', 'session': '마감'}

def get_realtime_us(ticker, fallback_close=0.0):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': 'https://m.stock.naver.com/'
    }
    naver_code = resolve_naver_us_code(ticker)
    candidate_codes = [naver_code] if '.' in naver_code else [f"{ticker}.O", f"{ticker}.N", f"{ticker}.A", ticker]
    now_et = datetime.now(ET)
    now_et_t = now_et.time()
    is_regular_clock = (now_et.weekday() < 5) and (time(9, 30) <= now_et_t < time(16, 0))

    for code in dict.fromkeys(candidate_codes):
        try:
            url = f"https://api.stock.naver.com/stock/{code}/basic"
            res = requests.get(url, headers=headers, timeout=2)
            if res.status_code == 200:
                data = res.json()
                reg_p = parse_float_safe(data.get('closePrice'))
                over_info = data.get('overMarketPriceInfo') or {}
                over_p = parse_float_safe(over_info.get('overPrice'))
                over_status = str(over_info.get('overMarketStatus') or '').upper()
                market_status = str(data.get('marketStatus') or '').upper()

                if is_regular_clock:
                    now_p = reg_p if (market_status == 'OPEN' and reg_p > 0) else (over_p if over_p > 0 else reg_p)
                    session_tag = '정규장'
                elif over_p > 0 and over_status in ('PRE', 'AFTER', 'OPEN'):
                    now_p = over_p
                    session_tag = '프리마켓' if (over_status == 'PRE' or time(4, 0) <= now_et_t < time(9, 30)) else '애프터마켓'
                elif reg_p > 0:
                    now_p = reg_p
                    session_tag = '정규장' if market_status == 'OPEN' else '정규장 종가'
                else:
                    continue

                if now_p <= 0:
                    continue

                name = data.get('stockNameEng') or data.get('stockName') or ticker
                raw_open = parse_float_safe(data.get('openPrice'), 0.0)
                open_p = raw_open if (session_tag == '정규장' and raw_open > 0) else now_p
                high_p = parse_float_safe(data.get('highPrice'), now_p) or now_p
                low_p = parse_float_safe(data.get('lowPrice'), now_p) or now_p
                vol = int(parse_float_safe(data.get('accumulatedTradingVolume'), 0))

                return {
                    'Name': name,
                    'Open': open_p,
                    'High': max(high_p, now_p, open_p) if session_tag == '정규장' else now_p,
                    'Low': min(low_p, now_p, open_p) if (session_tag == '정규장' and low_p > 0) else now_p,
                    'Close': now_p,
                    'Volume': vol,
                    'source': f'실시간 {session_tag}',
                    'session': session_tag
                }
        except Exception:
            continue

    try:
        url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1m&range=1d&includePrePost=true"
        res = requests.get(url, headers=headers, timeout=2)
        if res.status_code == 200:
            result = res.json().get('chart', {}).get('result')
            if result:
                meta = result[0].get('meta', {})
                market_state = str(meta.get('marketState') or '').upper()
                reg_p = parse_float_safe(meta.get('regularMarketPrice'))
                raw_open = parse_float_safe(meta.get('regularMarketOpen'), 0.0)
                closes = result[0].get('indicators', {}).get('quote', [{}])[0].get('close', [])
                valid_closes = [float(c) for c in closes if c is not None and c > 0]
                latest_bar_p = valid_closes[-1] if valid_closes else 0.0

                if is_regular_clock or market_state == 'REGULAR':
                    now_p = reg_p if reg_p > 0 else latest_bar_p
                    open_p = raw_open if raw_open > 0 else now_p
                    session_tag = '정규장'
                elif latest_bar_p > 0 and abs(latest_bar_p - reg_p) > 1e-4:
                    now_p = latest_bar_p
                    open_p = now_p
                    session_tag = '프리마켓' if ('PRE' in market_state or time(4, 0) <= now_et_t < time(9, 30)) else '애프터마켓'
                else:
                    now_p = reg_p if reg_p > 0 else latest_bar_p
                    open_p = now_p
                    session_tag = '정규장 종가'

                if now_p > 0:
                    return {
                        'Name': meta.get('shortName') or ticker,
                        'Open': open_p,
                        'High': max(now_p, open_p),
                        'Low': min(now_p, open_p),
                        'Close': now_p,
                        'Volume': int(meta.get('regularMarketVolume') or 0),
                        'source': f'Yahoo {session_tag}',
                        'session': session_tag
                    }
    except Exception:
        pass

    p = float(fallback_close)
    return {'Name': ticker, 'Open': p, 'High': p, 'Low': p, 'Close': p, 'Volume': 0, 'source': '기준 종가', 'session': '마감'}

def get_session_info(is_us):
    if not is_us:
        now_local = datetime.now(KST)
        open_t, close_t = time(9, 0), time(15, 30)
    else:
        now_local = datetime.now(ET)
        open_t, close_t = time(9, 30), time(16, 0)

    d = now_local.date()
    t = now_local.time()

    if d.weekday() < 5 and t < close_t:
        target_date = d
    else:
        target_date = d + timedelta(days=1)
        while target_date.weekday() >= 5:
            target_date += timedelta(days=1)

    is_intraday = (target_date == d) and (open_t <= t < close_t)
    is_post_close_weekday = (d.weekday() < 5) and (t >= close_t)

    if is_intraday:
        elapsed_sec = (now_local.hour * 3600 + now_local.minute * 60 + now_local.second) - (open_t.hour * 3600 + open_t.minute * 60)
        progress = float(np.clip(elapsed_sec / (390.0 * 60.0), 0.0, 1.0))
    else:
        elapsed_sec = -1
        progress = 0.0

    return now_local, target_date, is_intraday, is_post_close_weekday, progress, elapsed_sec

def round_price(price, is_us):
    if is_us:
        return round(float(price), 2) if price >= 1.0 else round(float(price), 4)
    if price >= 500000:
        return int(round(price, -3))
    elif price >= 200000:
        return int(round(price / 500.0) * 500)
    elif price >= 50000:
        return int(round(price, -2))
    elif price >= 20000:
        return int(round(price / 50.0) * 50)
    elif price >= 5000:
        return int(round(price, -1))
    elif price >= 2000:
        return int(round(price / 5.0) * 5)
    return int(round(price))

def fmt_price(price, is_us, usdkrw=None):
    if not is_us:
        return f"{int(price):,}원"
    usd_str = f"${price:,.2f}" if price >= 1.0 else f"${price:,.4f}"
    if usdkrw and usdkrw > 0:
        krw_val = int(round(price * usdkrw, -1))
        return f"{usd_str} ({krw_val:,}원)"
    return usd_str

@st.cache_resource(ttl=3600)
def build_cached_models(ticker, is_us, session_key, is_post_close_weekday, today_str):
    df = fetch_ohlcv_history(ticker, is_us=is_us, start_date='2023-01-01')
    if df is None or len(df) < 80:
        return None

    df['Open'] = np.where(df['Open'] <= 0, df['Close'], df['Open'])
    df['High'] = np.where(df['High'] <= 0, df['Close'], df['High'])
    df['Low'] = np.where(df['Low'] <= 0, df['Close'], df['Low'])

    today_ts = pd.Timestamp(today_str)
    if is_post_close_weekday:
        rt_close = get_realtime_us(ticker, df['Close'].iloc[-1]) if is_us else get_realtime_krx(ticker, df['Close'].iloc[-1])
        df.loc[today_ts] = [rt_close['Open'], rt_close['High'], rt_close['Low'], rt_close['Close'], rt_close['Volume']]
    else:
        df = df[df.index < today_ts]

    df = df.sort_index()
    if len(df) < 80:
        return None

    ma5 = df['Close'].rolling(5).mean()
    ma20 = df['Close'].rolling(20).mean()
    ma60 = df['Close'].rolling(60).mean()
    std20 = df['Close'].rolling(20).std()

    df['Disp_5'] = (df['Close'] / ma5) - 1.0
    df['Disp_20'] = (df['Close'] / ma20) - 1.0
    df['Disp_60'] = (df['Close'] / ma60) - 1.0
    df['BB_Pos'] = (df['Close'] - ma20) / (2.0 * std20 + 1e-8)

    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    df['RSI_14'] = 100.0 - (100.0 / (1.0 + gain / loss))

    tr = np.maximum(
        df['High'] - df['Low'],
        np.maximum(abs(df['High'] - df['Close'].shift(1)), abs(df['Low'] - df['Close'].shift(1)))
    )
    df['ATR_Ratio'] = tr.rolling(14).mean() / df['Close']

    df['Return_1d'] = df['Close'].pct_change(1)
    df['Return_3d'] = df['Close'].pct_change(3)
    df['Return_5d'] = df['Close'].pct_change(5)
    df['Vol_Ratio'] = df['Volume'] / (df['Volume'].rolling(20).mean() + 1.0)
    df['HL_Ratio'] = (df['High'] - df['Low']) / df['Close']
    df['Body_Ratio'] = (df['Close'] - df['Open']) / df['Open']
    df['Upper_Shadow'] = (df['High'] - np.maximum(df['Open'], df['Close'])) / df['Close']
    df['Lower_Shadow'] = (np.minimum(df['Open'], df['Close']) - df['Low']) / df['Close']
    df['DayOfWeek'] = df.index.dayofweek

    macro_df = load_macro_features(is_us=is_us)
    macro_cols = ['M1_Ret', 'M2_Ret', 'M3_Ret', 'M4_Ret'] if is_us else ['M1_Ret', 'M2_Ret', 'M3_Ret']

    for col in macro_cols:
        if col in macro_df.columns:
            s = macro_df[col].shift(1) if is_us else macro_df[col]
            df[col] = s.reindex(df.index).ffill().fillna(0.0)
        else:
            df[col] = 0.0

    df['T_Open'] = (df['Open'].shift(-1) - df['Close']) / df['Close']
    df['T_High'] = (df['High'].shift(-1) - df['Close']) / df['Close']
    df['T_Low'] = (df['Low'].shift(-1) - df['Close']) / df['Close']
    df['T_Close'] = (df['Close'].shift(-1) - df['Close']) / df['Close']
    df = df.replace([np.inf, -np.inf], np.nan)

    features = [
        'Disp_5', 'Disp_20', 'Disp_60', 'BB_Pos', 'RSI_14', 'ATR_Ratio',
        'Return_1d', 'Return_3d', 'Return_5d', 'Vol_Ratio',
        'HL_Ratio', 'Body_Ratio', 'Upper_Shadow', 'Lower_Shadow', 'DayOfWeek'
    ] + macro_cols

    base_row = df[features].iloc[[-1]].fillna(0).copy()
    for col in macro_cols:
        if col in macro_df.columns and not macro_df[col].dropna().empty:
            base_row[col] = float(macro_df[col].dropna().iloc[-1])

    base_close = float(df['Close'].iloc[-1])
    train_df = df.iloc[:-1].dropna(subset=features + ['T_Open', 'T_High', 'T_Low', 'T_Close'])
    if len(train_df) < 50:
        return None

    X = train_df[features]
    sample_weights = np.linspace(0.4, 1.6, len(X))
    split = int(len(X) * 0.85)

    val_m = HistGradientBoostingRegressor(loss='absolute_error', max_depth=5, learning_rate=0.04, max_iter=200, early_stopping=True, random_state=42)
    val_m.fit(X.iloc[:split], train_df['T_Close'].iloc[:split], sample_weight=sample_weights[:split])
    mae_pct = mean_absolute_error(train_df['T_Close'].iloc[split:], val_m.predict(X.iloc[split:])) * 100

    model_configs = {
        'T_Open': HistGradientBoostingRegressor(loss='absolute_error', max_depth=5, learning_rate=0.04, max_iter=200, early_stopping=True, random_state=42),
        'T_Close': HistGradientBoostingRegressor(loss='absolute_error', max_depth=5, learning_rate=0.04, max_iter=200, early_stopping=True, random_state=42),
        'T_High': HistGradientBoostingRegressor(loss='quantile', quantile=0.82, max_depth=5, learning_rate=0.04, max_iter=200, early_stopping=True, random_state=42),
        'T_Low': HistGradientBoostingRegressor(loss='quantile', quantile=0.18, max_depth=5, learning_rate=0.04, max_iter=200, early_stopping=True, random_state=42),
    }

    preds = {}
    for col, model in model_configs.items():
        model.fit(X, train_df[col], sample_weight=sample_weights)
        preds[col] = float(model.predict(base_row)[0])

    if is_us:
        macro_summary = (
            f"QQQ {float(base_row['M1_Ret'].iloc[0])*100:+.2f}%, "
            f"SOXX {float(base_row['M2_Ret'].iloc[0])*100:+.2f}%, "
            f"VIX {float(base_row['M3_Ret'].iloc[0])*100:+.2f}%"
        )
    else:
        macro_summary = (
            f"SOXX {float(base_row['M1_Ret'].iloc[0])*100:+.2f}%, "
            f"QQQ {float(base_row['M2_Ret'].iloc[0])*100:+.2f}%, "
            f"환율 {float(base_row['M3_Ret'].iloc[0])*100:+.2f}%"
        )

    return preds, base_close, mae_pct, macro_summary

# ==========================================
# 최상위 프래그먼트 정의 (중첩 정의로 인한 DOM 잔상 방지)
# ==========================================
@st.fragment(run_every=5)
def render_live_prediction_fragment(ticker, is_us, selected_name_hint, show_krw, auto_open_predict, use_news_weight):
    _render_prediction_body(ticker, is_us, selected_name_hint, show_krw, auto_open_predict, use_news_weight, is_auto=True)

def _render_prediction_body(ticker, is_us, selected_name_hint, show_krw, auto_open_predict, use_news_weight, is_auto=True):
    with st.container():
        now_local, target_date, is_intraday, is_post_close_weekday, progress, _ = get_session_info(is_us)
        session_key = f"{is_us}_{target_date}_{is_post_close_weekday}"

        if is_us and auto_open_predict:
            open_dt_et = datetime.combine(target_date, time(9, 30), tzinfo=ET)
            open_dt_kst = open_dt_et.astimezone(KST)
            sec_to_open = (open_dt_et - now_local).total_seconds()

            if 0 < sec_to_open <= 21600:
                components.html(
                    f"""
                    <div style="padding:10px 14px;border-radius:8px;background:#eef6ff;border:1px solid #b6d4fe;color:#084298;font-size:14px;font-family:sans-serif;">
                        ⏰ 미국 정규장 개장(한국 <b>{open_dt_kst.strftime('%H:%M')}</b>)까지 <b id="us_cd">--:--:--</b> 남음 — 개장 정각에 자동으로 시가 반영 예측이 전환됩니다.
                    </div>
                    <script>
                        let rem = {int(sec_to_open)};
                        function fmt(s) {{
                            const h = String(Math.floor(s / 3600)).padStart(2, '0');
                            const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
                            const sec = String(Math.max(0, s % 60)).padStart(2, '0');
                            return h + ':' + m + ':' + sec;
                        }}
                        document.getElementById('us_cd').innerText = fmt(rem);
                        setInterval(() => {{
                            if (rem > 0) rem -= 1;
                            document.getElementById('us_cd').innerText = fmt(rem);
                        }}, 1000);
                    </script>
                    """,
                    height=54,
                )

        result = build_cached_models(ticker, is_us, session_key, is_post_close_weekday, now_local.strftime('%Y-%m-%d'))
        if result is None:
            st.warning(f"`{ticker}` 데이터를 불러올 수 없거나 상장 기간이 너무 짧습니다(80거래일 미만). 티커를 다시 확인해주세요.")
            return

        preds, base_close, mae_pct, macro_summary = result
        usdkrw_rate = get_realtime_usdkrw() if (is_us and show_krw) else None

        rt = get_realtime_us(ticker, fallback_close=base_close) if is_us else get_realtime_krx(ticker, fallback_close=base_close)
        stock_title = rt['Name'] if rt['Name'] != ticker else selected_name_hint
        articles, news_score, pos_cnt, neg_cnt = fetch_realtime_news(ticker, stock_title, is_us=is_us, limit=8)

        news_adj = (news_score * 0.012) if use_news_weight else 0.0
        has_extended_quote = is_us and (not is_intraday) and (rt['Close'] > 0) and (abs(rt['Close'] - base_close) > 1e-4)

        if is_intraday:
            pred_open = round_price(rt['Open'] if rt['Open'] > 0 else rt['Close'], is_us)
            intraday_ret = (preds['T_Close'] - preds['T_Open']) + news_adj
            rem_ret = intraday_ret * (1.0 - progress)
            pred_close = round_price(rt['Close'] * (1.0 + rem_ret), is_us)
            up_margin = max(0.005, preds['T_High'] - preds['T_Open']) + max(0.0, news_adj)
            down_margin = min(-0.005, preds['T_Low'] - preds['T_Open']) + min(0.0, news_adj)
            pred_high = max(rt['High'], pred_open, pred_close, round_price(pred_open * (1.0 + up_margin), is_us))
            pred_low = min(rt['Low'], pred_open, pred_close, round_price(pred_open * (1.0 + down_margin), is_us))
        elif has_extended_quote:
            pred_open = round_price(rt['Close'], True)
            intraday_delta = (preds['T_Close'] - preds['T_Open']) + news_adj
            pred_close = round_price(rt['Close'] * (1.0 + intraday_delta), True)
            pred_high = max(pred_open, pred_close, round_price(rt['Close'] * (1.0 + max(0.0, preds['T_High'] - preds['T_Open']) + max(0, news_adj)), True))
            pred_low = min(pred_open, pred_close, round_price(rt['Close'] * (1.0 + min(0.0, preds['T_Low'] - preds['T_Open']) + min(0, news_adj)), True))
        else:
            pred_open = round_price(base_close * (1.0 + preds['T_Open'] + news_adj * 0.5), is_us)
            pred_close = round_price(base_close * (1.0 + preds['T_Close'] + news_adj), is_us)
            pred_high = max(pred_open, pred_close, round_price(base_close * (1.0 + preds['T_High'] + max(0, news_adj)), is_us))
            pred_low = min(pred_open, pred_close, round_price(base_close * (1.0 + preds['T_Low'] + min(0, news_adj)), is_us))

        weights = [0.0, 0.25, 0.40, 0.50, 0.62, 0.78, 0.92, 1.0]
        if not is_us:
            slots = ['09:00 (시가)', '10:00', '11:00', '12:00', '13:00', '14:00', '15:00', '15:30 (마감)']
            close_label = f"{target_date.strftime('%Y-%m-%d')} 15:30 KST 장 마감"
        else:
            us_times = [time(9, 30), time(10, 30), time(11, 30), time(12, 30), time(13, 30), time(14, 30), time(15, 30), time(16, 0)]
            slots = []
            for idx, st_t in enumerate(us_times):
                dt_et = datetime.combine(target_date, st_t, tzinfo=ET)
                dt_kst = dt_et.astimezone(KST)
                tag = " (개장)" if idx == 0 else (" (마감)" if idx == len(us_times) - 1 else "")
                slots.append(f"{st_t.strftime('%H:%M')} ET / 한국 {dt_kst.strftime('%H:%M')}{tag}")
            close_kst = datetime.combine(target_date, time(16, 0), tzinfo=ET).astimezone(KST)
            close_label = f"{target_date.strftime('%Y-%m-%d')} 16:00 ET (한국 {close_kst.strftime('%m-%d %H:%M')}) 장 마감"

        start_p = rt['Close'] if is_intraday else pred_open
        rows = []
        valid_short_labels, valid_prices = [], []

        for s, w in zip(slots, weights):
            if is_intraday and w < progress:
                continue
            adj_w = (w - progress) / max(1e-6, (1.0 - progress)) if is_intraday else w
            p = round_price(start_p + (pred_close - start_p) * adj_w, is_us)
            valid_short_labels.append(s.split()[0])
            valid_prices.append(p)
            rows.append({"시간대": s, "예상 주가": fmt_price(p, is_us, usdkrw_rate), "기준가 대비": f"{((p - base_close)/base_close)*100:+.2f}%"})

        now_vs_prev_pct = ((rt['Close'] - base_close) / base_close) *
