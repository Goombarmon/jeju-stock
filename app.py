import streamlit as st
import FinanceDataReader as fdr
import pandas as pd
import numpy as np
import requests
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from urllib.parse import quote
from email.utils import parsedate_to_datetime
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="한·미 주식 AI 장 마감 예측기", layout="centered")

KST = ZoneInfo('Asia/Seoul')
ET = ZoneInfo('America/New_York')

POS_WORDS = [
    '수주', '최대 실적', '최대실적', '호실적', '급등', '상승', '신고가', '공급계약',
    '흑자', '성장', '돌파', '강세', '기대', '상향', '수혜', '개발', '양산', '특허', '상한가',
    '계약', '승인', '협력', '파트너십', '호조', '반등', '매수', '확대',
    'surge', 'beat', 'record', 'rally', 'upgrade', 'growth', 'partnership', 'bullish',
    'soar', 'jump', 'gain', 'deal', 'contract', 'launch', 'approve', 'buy'
]
NEG_WORDS = [
    '적자', '하락', '급락', '약세', '우려', '유상증자', '전환사채', '피크아웃',
    '둔화', '축소', '하향', '소송', '제재', '이탈', '손실', '부진', '매도', '하한가',
    '적자전환', '감소', '악화', '취소', '지연', '조사', '과징금',
    'drop', 'miss', 'plunge', 'downgrade', 'lawsuit', 'offering', 'bearish', 'slump',
    'fall', 'decline', 'cut', 'loss', 'warn', 'delay', 'investigation', 'sell'
]

@st.cache_data(ttl=86400)
def load_krx_list():
    try:
        krx = fdr.StockListing('KRX')
        krx = krx[krx['Code'].str.len() == 6].copy()
        krx['label'] = krx['Name'] + " (" + krx['Code'] + ")"
        return dict(zip(krx['label'], krx['Code']))
    except Exception:
        return {
            "제주반도체 (080220)": "080220",
            "삼성전자 (005930)": "005930",
            "SK하이닉스 (000660)": "000660",
            "한미반도체 (042700)": "042700"
        }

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

@st.cache_data(ttl=120)
def get_realtime_usdkrw():
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    try:
        url = "https://api.stock.naver.com/marketindex/exchange/FX_USDKRW"
        res = requests.get(url, headers=headers, timeout=4)
        if res.status_code == 200:
            data = res.json()
            info = data.get('exchangeInfo') or data
            rate = parse_float_safe(info.get('calcPrice') or info.get('closePrice'))
            if rate > 500:
                return rate
    except Exception:
        pass

    try:
        res = requests.get("https://open.er-api.com/v6/latest/USD", timeout=4)
        if res.status_code == 200:
            rate = parse_float_safe(res.json().get('rates', {}).get('KRW'))
            if rate > 500:
                return rate
    except Exception:
        pass

    try:
        url = "https://query2.finance.yahoo.com/v8/finance/chart/KRW=X?interval=1m&range=1d"
        res = requests.get(url, headers=headers, timeout=4)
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
        res = requests.get(url, headers=headers, timeout=4)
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

def fetch_realtime_news(ticker, stock_name, is_us=False, limit=8):
    """국내(네이버 종목뉴스 API) / 미국(네이버 해외뉴스 API + Yahoo RSS + Google RSS 다중 수집)"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': 'https://m.stock.naver.com/'
    }
    raw_items = []

    if not is_us:
        # 1. 국내주식: 네이버 증권 종목 전용 뉴스 API
        try:
            url = f"https://m.stock.naver.com/api/news/stock/{ticker}?pageSize={limit}&page=1"
            res = requests.get(url, headers=headers, timeout=5)
            if res.status_code == 200:
                data = res.json()
                clusters = data if isinstance(data, list) else data.get('items', [])
                for group in clusters:
                    items = group.get('items', [group]) if isinstance(group, dict) else []
                    for it in items:
                        title = str(it.get('title') or it.get('tit') or '').strip()
                        oid = str(it.get('officeId') or it.get('oid') or '')
                        aid = str(it.get('articleId') or it.get('aid') or '')
                        press = str(it.get('officeName') or it.get('ohnm') or '언론사')
                        dt_raw = str(it.get('datetime') or it.get('dt') or '')
                        if len(dt_raw) >= 12:
                            time_str = f"{dt_raw[4:6]}-{dt_raw[6:8]} {dt_raw[8:10]}:{dt_raw[10:12]}"
                        else:
                            time_str = ''
                        link = f"https://n.news.naver.com/mnews/article/{oid}/{aid}" if (oid and aid) else str(it.get('link') or '')
                        if title and link:
                            raw_items.append({'title': title, 'press': press, 'time': time_str, 'link': link})
        except Exception:
            pass
    else:
        # 1. 미국주식 1순위: 네이버 해외주식 종목 뉴스 API (한글 기사)
        naver_code = resolve_naver_us_code(ticker)
        for code in dict.fromkeys([naver_code, f"{ticker}.O", f"{ticker}.N", ticker]):
            if len(raw_items) >= limit:
                break
            try:
                url = f"https://api.stock.naver.com/news/worldstock/stock/{code}?pageSize={limit}&page=1"
                res = requests.get(url, headers=headers, timeout=5)
                if res.status_code == 200:
                    data = res.json()
                    clusters = data if isinstance(data, list) else data.get('items', [])
                    for group in clusters:
                        items = group.get('items', [group]) if isinstance(group, dict) else []
                        for it in items:
                            title = str(it.get('title') or it.get('tit') or '').strip()
                            oid = str(it.get('officeId') or it.get('oid') or '')
                            aid = str(it.get('articleId') or it.get('aid') or '')
                            press = str(it.get('officeName') or it.get('ohnm') or '네이버해외')
                            dt_raw = str(it.get('datetime') or it.get('dt') or '')
                            if len(dt_raw) >= 12:
                                time_str = f"{dt_raw[4:6]}-{dt_raw[6:8]} {dt_raw[8:10]}:{dt_raw[10:12]}"
                            else:
                                time_str = ''
                            link = f"https://n.news.naver.com/mnews/article/{oid}/{aid}" if (oid and aid) else str(it.get('link') or '')
                            if title and link:
                                raw_items.append({'title': title, 'press': press, 'time': time_str, 'link': link})
            except Exception:
                continue

        # 2. 미국주식 2순위: Yahoo Finance 티커 전용 RSS (영문 최신 속보)
        if len(raw_items) < limit:
            try:
                y_rss = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote(ticker)}&region=US&lang=en-US"
                res = requests.get(y_rss, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
                if res.status_code == 200:
                    root = ET.fromstring(res.content)
                    for item in root.findall('.//item')[:limit]:
                        title = item.findtext('title', '').strip()
                        link = item.findtext('link', '').strip()
                        pub_raw = item.findtext('pubDate', '').strip()
                        try:
                            time_str = parsedate_to_datetime(pub_raw).astimezone(KST).strftime('%m-%d %H:%M')
                        except Exception:
                            time_str = ''
                        if title and link:
                            raw_items.append({'title': title, 'press': 'Yahoo Finance', 'time': time_str, 'link': link})
            except Exception:
                pass

    # 3. 공통 보조: 위 API 결과가 부족할 때 Google News RSS 보충
    if len(raw_items) < 3:
        try:
            q_str = f"{ticker} stock" if is_us else f"{stock_name} 주가"
            hl_param = "hl=en-US&gl=US&ceid=US:en" if is_us else "hl=ko&gl=KR&ceid=KR:ko"
            rss_url = f"https://news.google.com/rss/search?q={quote(q_str)}&{hl_param}"
            res = requests.get(rss_url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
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

    # 중복 기사 제거 및 호재/악재 점수 산출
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
        res = requests.get(url, headers=headers, timeout=4)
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
    for code in dict.fromkeys(candidate_codes):
        try:
            url = f"https://api.stock.naver.com/stock/{code}/basic"
            res = requests.get(url, headers=headers, timeout=4)
            if res.status_code == 200:
                data = res.json()
                reg_p = parse_float_safe(data.get('closePrice'))
                over_info = data.get('overMarketPriceInfo') or {}
                over_p = parse_float_safe(over_info.get('overPrice'))
                over_status = str(over_info.get('overMarketStatus') or '').upper()
                market_status = str(data.get('marketStatus') or '').upper()

                if over_p > 0 and over_status in ('PRE', 'AFTER', 'OPEN'):
                    now_p = over_p
                    session_tag = '프리마켓' if over_status == 'PRE' else '애프터마켓'
                elif reg_p > 0:
                    now_p = reg_p
                    session_tag = '정규장' if market_status == 'OPEN' else '정규장 종가'
                else:
                    continue

                name = data.get('stockNameEng') or data.get('stockName') or ticker
                open_p = parse_float_safe(data.get('openPrice'), now_p) or now_p
                high_p = parse_float_safe(data.get('highPrice'), now_p) or now_p
                low_p = parse_float_safe(data.get('lowPrice'), now_p) or now_p
                vol = int(parse_float_safe(data.get('accumulatedTradingVolume'), 0))

                return {
                    'Name': name,
                    'Open': open_p if session_tag == '정규장' else now_p,
                    'High': max(high_p, now_p) if session_tag == '정규장' else now_p,
                    'Low': min(low_p, now_p) if (session_tag == '정규장' and low_p > 0) else now_p,
                    'Close': now_p,
                    'Volume': vol,
                    'source': f'실시간 {session_tag}',
                    'session': session_tag
                }
        except Exception:
            continue

    try:
        url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1m&range=1d&includePrePost=true"
        res = requests.get(url, headers=headers, timeout=4)
        if res.status_code == 200:
            result = res.json().get('chart', {}).get('result')
            if result:
                meta = result[0].get('meta', {})
                market_state = str(meta.get('marketState') or '').upper()
                reg_p = parse_float_safe(meta.get('regularMarketPrice'))
                closes = result[0].get('indicators', {}).get('quote', [{}])[0].get('close', [])
                valid_closes = [float(c) for c in closes if c is not None and c > 0]
                latest_bar_p = valid_closes[-1] if valid_closes else 0.0

                if market_state != 'REGULAR' and latest_bar_p > 0 and abs(latest_bar_p - reg_p) > 1e-4:
                    now_p = latest_bar_p
                    session_tag = '프리마켓' if 'PRE' in market_state else '애프터마켓'
                else:
                    now_p = reg_p if reg_p > 0 else latest_bar_p
                    session_tag = '정규장' if market_state == 'REGULAR' else '정규장 종가'

                if now_p > 0:
                    return {
                        'Name': meta.get('shortName') or ticker,
                        'Open': now_p,
                        'High': now_p,
                        'Low': now_p,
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
        elapsed_min = (now_local.hour * 60 + now_local.minute) - (open_t.hour * 60 + open_t.minute)
        progress = float(np.clip(elapsed_min / 390.0, 0.0, 1.0))
    else:
        progress = 0.0

    return now_local, target_date, is_intraday, is_post_close_weekday, progress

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
    try:
        df = fdr.DataReader(ticker, '2023-01-01')[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    except Exception:
        return None

    df = df[df['Close'] > 0].copy()
    if len(df) < 80:
        return None

    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep='last')].sort_index()

    df['Open'] = np.where(df['Open'] <= 0, df['Close'], df['Open'])
    df['High'] = np.where(df['High'] <= 0, df['Close'], df['High'])
    df['Low'] = np.where(df['Low'] <= 0, df['Close'], df['Low'])

    today_ts = pd.
