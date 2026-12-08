import math
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import requests
import re
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote
from email.utils import parsedate_to_datetime
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

st.set_page_config(page_title="한·미 주식 AI 장 마감 예측기", layout="centered")

# 5초 갱신 중 기존 DOM이 사라지거나 흐려지지 않도록 고정 + 숫자 폭 고정(tabular-nums)
st.markdown(
    """
    <style>
    div[data-stale="true"] {
        opacity: 1 !important;
        transition: none !important;
    }
    .prob-box {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 12px;
        padding: 14px 16px;
        margin: 10px 0 12px 0;
        background: rgba(128, 128, 128, 0.04);
        font-variant-numeric: tabular-nums;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 8px;
    }
    .prob-up-text {
        color: #d93025;
        font-size: 21px;
        font-weight: 800;
    }
    .prob-down-text {
        color: #1976d2;
        font-size: 21px;
        font-weight: 800;
    }
    .prob-bar-wrap {
        display: flex;
        width: 100%;
        height: 14px;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(128, 128, 128, 0.15);
    }
    .prob-bar-up {
        background: linear-gradient(90deg, #ff5252, #d93025);
        height: 100%;
        transition: width 0.35s ease;
    }
    .prob-bar-down {
        background: linear-gradient(90deg, #1976d2, #42a5f5);
        height: 100%;
        transition: width 0.35s ease;
    }
    .prob-sub {
        margin-top: 7px;
        font-size: 12.5px;
        opacity: 0.78;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 6px;
    }
    .live-kpi-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px;
        margin: 10px 0 14px 0;
        font-variant-numeric: tabular-nums;
    }
    .live-kpi-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 12px 14px;
        background: rgba(128, 128, 128, 0.04);
    }
    .live-kpi-label {
        font-size: 13px;
        opacity: 0.78;
        margin-bottom: 4px;
    }
    .live-kpi-value {
        font-size: 24px;
        font-weight: 700;
        line-height: 1.25;
        margin-bottom: 6px;
    }
    .live-kpi-badge {
        display: inline-block;
        font-size: 12px;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .badge-up {
        background: rgba(220, 53, 69, 0.14);
        color: #d93025;
    }
    .badge-down {
        background: rgba(25, 118, 210, 0.14);
        color: #1976d2;
    }
    .badge-neutral {
        background: rgba(46, 125, 50, 0.14);
        color: #2e7d32;
    }
    .live-slot-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 14px;
        font-variant-numeric: tabular-nums;
        margin-bottom: 8px;
    }
    .live-slot-table th, .live-slot-table td {
        border: 1px solid rgba(128, 128, 128, 0.22);
        padding: 8px 12px;
        text-align: left;
    }
    .live-slot-table th {
        background: rgba(128, 128, 128, 0.08);
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

KST = ZoneInfo('Asia/Seoul')
ET = ZoneInfo('America/New_York')
REQ_TIMEOUT = (1.5, 2.5)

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

KRX_PRIORITY = {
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

US_PRIORITY = {
    "NVDA": "NVIDIA 엔비디아", "AAPL": "Apple 애플", "MSFT": "Microsoft 마이크로소프트",
    "AMZN": "Amazon 아마존", "GOOGL": "Alphabet 구글", "META": "Meta 메타",
    "TSLA": "Tesla 테슬라", "AVGO": "Broadcom 브로드컴", "AMD": "AMD",
    "TSM": "TSMC", "MU": "Micron 마이크론", "QCOM": "Qualcomm 퀄컴",
    "ARM": "ARM", "ASML": "ASML", "INTC": "Intel 인텔",
    "AMAT": "Applied Materials", "LRCX": "Lam Research", "SMCI": "Super Micro",
    "PLTR": "Palantir 팔란티어", "ORCL": "Oracle 오라클", "CRM": "Salesforce",
    "NOW": "ServiceNow", "CRWD": "CrowdStrike", "PANW": "Palo Alto Networks",
    "NFLX": "Netflix 넷플릭스", "COIN": "Coinbase 코인베이스", "MSTR": "MicroStrategy",
    "HOOD": "Robinhood", "IONQ": "IonQ 아이온큐", "RGTI": "Rigetti 리게티",
    "QBTS": "D-Wave Quantum", "LAES": "SEALSQ 실스크", "RKLB": "Rocket Lab",
    "ASTS": "AST SpaceMobile", "LUNR": "Intuitive Machines", "GEV": "GE Vernova",
    "VST": "Vistra 비스트라", "CEG": "Constellation Energy", "OKLO": "Oklo 오클로",
    "SMR": "NuScale Power", "LLY": "Eli Lilly 일라이릴리", "NVO": "Novo Nordisk",
    "UNH": "UnitedHealth", "JPM": "JPMorgan", "BAC": "Bank of America",
    "V": "Visa", "MA": "Mastercard", "WMT": "Walmart",
    "COST": "Costco 코스트코", "XOM": "Exxon Mobil", "CVX": "Chevron",
    "SOXL": "SOXL 반도체 3배 ETF", "TQQQ": "TQQQ 나스닥 3배 ETF",
    "QQQ": "QQQ 나스닥100 ETF", "SPY": "SPY S&P500 ETF",
    "SNOW": "Snowflake", "DDOG": "Datadog", "NET": "Cloudflare",
    "ZS": "Zscaler", "MDB": "MongoDB", "SHOP": "Shopify",
    "SQ": "Block", "PYPL": "PayPal", "UBER": "Uber",
    "ABNB": "Airbnb", "DASH": "DoorDash", "SPOT": "Spotify",
    "RBLX": "Roblox", "U": "Unity", "APP": "AppLovin",
    "MRVL": "Marvell Technology", "ON": "ON Semiconductor", "KLAC": "KLA Corp",
    "SNPS": "Synopsys", "CDNS": "Cadence Design", "TXN": "Texas Instruments",
    "ADI": "Analog Devices", "NXPI": "NXP Semiconductors", "WDC": "Western Digital",
    "STX": "Seagate", "DELL": "Dell Technologies", "HPE": "Hewlett Packard Ent",
    "ANET": "Arista Networks", "CSCO": "Cisco", "IBM": "IBM",
    "QUBT": "Quantum Computing", "ARQQ": "Arqit Quantum", "SOUN": "SoundHound AI",
    "BBAI": "BigBear.ai", "AI": "C3.ai", "PATH": "UiPath",
    "MARA": "MARA Holdings", "RIOT": "Riot Platforms", "CLSK": "CleanSpark",
    "IREN": "Iris Energy", "HUT": "Hut 8", "BITF": "Bitfarms",
    "RIVN": "Rivian", "LCID": "Lucid", "NIO": "NIO",
    "XPEV": "XPeng", "LI": "Li Auto", "F": "Ford", "GM": "General Motors"
}

def parse_float_safe(val, default=0.0):
    if val is None:
        return default
    try:
        return float(str(val).replace(',', '').strip())
    except ValueError:
        return default

def _fetch_naver_krx_pages(pages_per_market=3):
    """네이버 증권 시가총액 순위 API로 코스피·코스닥 핵심 상위 종목 및 실시간 시세 고속 수집"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': 'https://m.stock.naver.com/'
    }
    collected = {}
    total_kospi, total_kosdaq = 0, 0

    def fetch_one(market, page):
        try:
            url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize=100"
            res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
            if res.status_code == 200:
                j = res.json()
                return market, int(j.get('totalCount') or 0), j.get('stocks') or []
        except Exception:
            pass
        return market, 0, []

    tasks = [(m, p) for m in ['KOSPI', 'KOSDAQ'] for p in range(1, pages_per_market + 1)]
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(fetch_one, m, p) for m, p in tasks]
        try:
            for fut in as_completed(futures, timeout=4.5):
                try:
                    market, tot_cnt, stocks = fut.result(timeout=1.0)
                    if market == 'KOSPI' and tot_cnt > 0:
                        total_kospi = max(total_kospi, tot_cnt)
                    elif market == 'KOSDAQ' and tot_cnt > 0:
                        total_kosdaq = max(total_kosdaq, tot_cnt)

                    for s in stocks:
                        code = str(s.get('itemCode') or '').strip()
                        name = str(s.get('stockName') or '').strip()
                        if len(code) == 6 and code.isdigit() and name and code not in collected:
                            close_p = int(parse_float_safe(s.get('closePrice')))
                            open_p = int(parse_float_safe(s.get('openPrice'), close_p)) or close_p
                            high_p = int(parse_float_safe(s.get('highPrice'), close_p)) or close_p
                            low_p = int(parse_float_safe(s.get('lowPrice'), close_p)) or close_p
                            vol = int(parse_float_safe(s.get('accumulatedTradingVolume')))
                            ret = parse_float_safe(s.get('fluctuationsRatio'))
                            collected[code] = {
                                'name': name,
                                'market': market,
                                'price': close_p,
                                'open': open_p,
                                'high': max(high_p, close_p),
                                'low': min(low_p, close_p) if low_p > 0 else close_p,
                                'vol': vol,
                                'ret': ret,
                                'val': float(close_p) * float(vol)
                            }
                except Exception:
                    continue
        except Exception:
            pass

    listed_total = (total_kospi + total_kosdaq) if (total_kospi + total_kosdaq) > 0 else max(len(collected), 2600)
    return collected, listed_total

@st.cache_data(ttl=86400)
def load_full_krx_universe():
    """코스피 + 코스닥 전체 상장 종목 목록 (드롭다운 검색용)"""
    collected, _ = _fetch_naver_krx_pages(pages_per_market=15)

    if len(collected) < 500:
        try:
            res = requests.get(
                "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13",
                headers={'User-Agent': 'Mozilla/5.0'},
                timeout=(2.0, 3.5)
            )
            if res.status_code == 200:
                html_txt = res.content.decode('euc-kr', errors='ignore')
                for tr_m in re.findall(r'<tr[^>]*>(.*?)</tr>', html_txt, flags=re.S):
                    tds = [re.sub(r'<[^>]+>', '', td).strip() for td in re.findall(r'<td[^>]*>(.*?)</td>', tr_m, flags=re.S)]
                    if len(tds) >= 3:
                        name, code = tds[0], tds[2].zfill(6)
                        if len(code) == 6 and code.isdigit() and name and code not in collected:
                            collected[code] = {'name': name}
        except Exception:
            pass

    ordered_items = []
    seen_codes = set()
    for name, code in KRX_PRIORITY.items():
        disp_name = collected[code]['name'] if code in collected else name
        ordered_items.append((f"{disp_name} ({code})", code, disp_name))
        seen_codes.add(code)

    for code, info in collected.items():
        if code not in seen_codes:
            ordered_items.append((f"{info['name']} ({code})", code, info['name']))
            seen_codes.add(code)

    return ordered_items

@st.cache_data(ttl=60)
def get_live_krx_screening_pool(limit=60):
    """전종목 중 시가총액·거래대금 상위 600종목 고속 스캔 → 유망 후보군 반환"""
    collected, listed_total = _fetch_naver_krx_pages(pages_per_market=3)
    if not collected:
        return [(name, code, None) for name, code in list(KRX_PRIORITY.items())[:limit]], listed_total

    active = [
        (code, info) for code, info in collected.items()
        if info['price'] >= 1000 and info['vol'] >= 5000
    ]
    active.sort(key=lambda x: x[1]['val'] * (1.0 + max(0.0, x[1]['ret']) * 0.08), reverse=True)

    candidates = []
    for code, info in active[:limit]:
        rt = {
            'Name': info['name'],
            'Open': info['open'],
            'High': info['high'],
            'Low': info['low'],
            'Close': info['price'],
            'Volume': info['vol'],
            'source': '네이버 일괄실시간',
            'session': '정규장'
        }
        candidates.append((info['name'], code, rt))
    return candidates, listed_total

@st.cache_data(ttl=86400)
def load_full_us_universe():
    """미국 NASDAQ / NYSE / AMEX 전체 상장 종목 및 ETF 목록 (드롭다운 검색용)"""
    headers = {'User-Agent': 'JejuStockPredictor/1.0 contact@example.com'}
    collected = {}

    def fetch_txt(url):
        try:
            res = requests.get(url, headers=headers, timeout=(2.0, 3.0))
            if res.status_code == 200:
                return res.text.splitlines()
        except Exception:
            pass
        return []

    with ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(fetch_txt, "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt")
        f2 = executor.submit(fetch_txt, "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt")
        try:
            nasdaq_lines = f1.result(timeout=4.0)
        except Exception:
            nasdaq_lines = []
        try:
            other_lines = f2.result(timeout=4.0)
        except Exception:
            other_lines = []

    for line in nasdaq_lines[1:]:
        parts = line.split('|')
        if len(parts) >= 7:
            sym = parts[0].strip().upper()
            sec_name = parts[1].strip()
            test_issue = parts[3].strip().upper()
            if sym and test_issue != 'Y' and not sym.startswith('FILE CREATION') and sym.isalpha() and len(sym) <= 5:
                collected[sym] = sec_name

    for line in other_lines[1:]:
        parts = line.split('|')
        if len(parts) >= 7:
            sym = parts[0].strip().upper()
            sec_name = parts[1].strip()
            test_issue = parts[6].strip().upper()
            if sym and test_issue != 'Y' and not sym.startswith('FILE CREATION') and sym.isalpha() and len(sym) <= 5:
                if sym not in collected:
                    collected[sym] = sec_name

    if len(collected) < 1000:
        try:
            res = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=(2.0, 3.0))
            if res.status_code == 200:
                for item in res.json().values():
                    sym = str(item.get('ticker') or '').strip().upper()
                    title = str(item.get('title') or '').strip()
                    if sym and sym.isalpha() and len(sym) <= 5 and sym not in collected:
                        collected[sym] = title
        except Exception:
            pass

    ordered_items = []
    seen_syms = set()
    for sym, alias in US_PRIORITY.items():
        ordered_items.append((f"{alias} ({sym})", sym, alias))
        seen_syms.add(sym)

    for sym in sorted(collected.keys()):
        if sym not in seen_syms:
            clean_name = collected[sym].split(' - ')[0].strip()
            if len(clean_name) > 42:
                clean_name = clean_name[:40] + "…"
            ordered_items.append((f"{clean_name} ({sym})", sym, clean_name))
            seen_syms.add(sym)

    return ordered_items

@st.cache_data(ttl=60)
def get_us_market_wide_candidates(limit=60):
    """미국 전종목 스크리너 + 대표 유동성 풀 결합 (최대 3.5초 내 완료 보장)"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'application/json'
    }
    scr_ids = ['most_actives', 'day_gainers', 'growth_technology_stocks', 'small_cap_gainers']
    candidates = []
    seen = set()

    def fetch_scr(scr_id):
        try:
            url = f"https://query2.finance.yahoo.com/v1/finance/screener/predefined/saved?formatted=false&scrIds={scr_id}&count=35"
            res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
            if res.status_code == 200:
                results = res.json().get('finance', {}).get('result') or []
                if results:
                    return results[0].get('quotes') or []
        except Exception:
            pass
        return []

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_scr, sid) for sid in scr_ids]
        try:
            for fut in as_completed(futures, timeout=3.5):
                try:
                    quotes = fut.result(timeout=1.0)
                    for q in quotes:
                        sym = str(q.get('symbol') or '').strip().upper()
                        price = parse_float_safe(q.get('regularMarketPrice'))
                        vol = parse_float_safe(q.get('regularMarketVolume'))
                        if sym and sym.isalpha() and len(sym) <= 5 and price >= 1.5 and vol >= 100000 and sym not in seen:
                            name = US_PRIORITY.get(sym) or q.get('shortName') or sym
                            open_p = parse_float_safe(q.get('regularMarketOpen'), price) or price
                            high_p = parse_float_safe(q.get('regularMarketDayHigh'), price) or price
                            low_p = parse_float_safe(q.get('regularMarketDayLow'), price) or price
                            rt = {
                                'Name': name,
                                'Open': open_p,
                                'High': max(high_p, price),
                                'Low': min(low_p, price) if low_p > 0 else price,
                                'Close': price,
                                'Volume': int(vol),
                                'source': 'Yahoo 스크리너 실시간',
                                'session': '정규장'
                            }
                            candidates.append((name, sym, rt))
                            seen.add(sym)
                except Exception:
                    continue
        except Exception:
            pass

    for sym, alias in US_PRIORITY.items():
        if len(candidates) >= limit:
            break
        if sym not in seen:
            candidates.append((alias, sym, None))
            seen.add(sym)

    return candidates[:limit], 9800

def _normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def calc_realtime_probabilities(
    base_close, now_p, pred_close, rt, is_intraday, has_extended_quote,
    progress, news_score, use_news_weight, base_prob_up, resid_std
):
    sigma = max(0.006, float(resid_std))
    rem_factor = math.sqrt(max(0.08, 1.0 - progress)) if is_intraday else 1.0
    rem_sigma = max(0.003, sigma * rem_factor)

    rem_ret = (pred_close - now_p) / max(1e-8, now_p)

    live_momentum_z = 0.0
    if is_intraday and rt.get('Open', 0) > 0:
        intraday_move = (now_p - rt['Open']) / rt['Open']
        day_span = rt['High'] - rt['Low']
        range_pos = ((now_p - rt['Low']) / day_span - 0.5) if day_span > 0 else 0.0
        live_momentum_z = (intraday_move / sigma) * 0.25 + range_pos * 0.30
    elif has_extended_quote and base_close > 0:
        ext_move = (now_p - base_close) / base_close
        live_momentum_z = (ext_move / sigma) * 0.25

    news_z = (news_score * 0.25) if use_news_weight else 0.0

    total_ret = (pred_close - base_close) / max(1e-8, base_close)
    z_vs_prev = (total_ret / rem_sigma) + (live_momentum_z * 0.5) + news_z
    dist_prob_prev = _normal_cdf(z_vs_prev)
    clf_weight = 0.20 if is_intraday else 0.40
    prob_up_prev = float(np.clip(((clf_weight * base_prob_up) + ((1.0 - clf_weight) * dist_prob_prev)) * 100.0, 2.0, 98.0))
    prob_down_prev = round(100.0 - prob_up_prev, 1)
    prob_up_prev = round(100.0 - prob_down_prev, 1)

    if abs(now_p - base_close) <= 1e-6 and not is_intraday:
        prob_up_now, prob_down_now = prob_up_prev, prob_down_prev
    else:
        z_from_now = (rem_ret / rem_sigma) + live_momentum_z + news_z
        prob_up_now = float(np.clip(_normal_cdf(z_from_now) * 100.0, 3.0, 97.0))
        prob_down_now = round(100.0 - prob_up_now, 1)
        prob_up_now = round(100.0 - prob_down_now, 1)

    return prob_up_now, prob_down_now, prob_up_prev, prob_down_prev

def _fetch_yahoo_chart_raw(symbol, range_str='3y', tz_target=ET):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept': 'application/json'
    }
    for host in ['query2.finance.yahoo.com', 'query1.finance.yahoo.com']:
        try:
            url = f"https://{host}/v8/finance/chart/{quote(symbol)}?range={range_str}&interval=1d"
            res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
            if res.status_code == 200:
                result = res.json().get('chart', {}).get('result')
                if result:
                    meta = result[0].get('meta') or {}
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
                            dt = pd.Timestamp(ts, unit='s', tz='UTC').tz_convert(tz_target).tz_localize(None).normalize()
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
                        df = df[~df.index.duplicated(keep='last')]
                        return df, meta
        except Exception:
            continue
    return None, {}

def fetch_ohlcv_history_raw(ticker, is_us=False, range_str='3y', count_krx=850):
    if is_us:
        df, meta = _fetch_yahoo_chart_raw(ticker, range_str=range_str, tz_target=ET)
        return df, meta

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': f'https://finance.naver.com/item/main.naver?code={ticker}'
    }
    try:
        url = f"https://fchart.stock.naver.com/sise.nhn?symbol={ticker}&timeframe=day&count={count_krx}&requestType=0"
        res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
        if res.status_code == 200 and b'<item' in res.content:
            text = res.content.decode('euc-kr', errors='ignore')
            matches = re.findall(r'data="([^"]+)"', text)
            rows = []
            for m in matches:
                parts = m.split('|')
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
                return df[~df.index.duplicated(keep='last')], {}
    except Exception:
        pass

    for suffix in ['.KS', '.KQ']:
        df, meta = _fetch_yahoo_chart_raw(f"{ticker}{suffix}", range_str=range_str, tz_target=KST)
        if df is not None and len(df) >= 80:
            meta['_krx_symbol'] = f"{ticker}{suffix}"
            return df, meta

    return None, {}

@st.cache_data(ttl=120)
def get_realtime_usdkrw():
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    try:
        url = "https://api.stock.naver.com/marketindex/exchange/FX_USDKRW"
        res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
        if res.status_code == 200:
            data = res.json()
            info = data.get('exchangeInfo') or data
            rate = parse_float_safe(info.get('calcPrice') or info.get('closePrice'))
            if rate > 500:
                return rate
    except Exception:
        pass

    try:
        res = requests.get("https://open.er-api.com/v6/latest/USD", timeout=REQ_TIMEOUT)
        if res.status_code == 200:
            rate = parse_float_safe(res.json().get('rates', {}).get('KRW'))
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
        {'SOXX': 'M1_Ret', 'QQQ': 'M2_Ret', 'KRW=X': 'M3_Ret'}
    )
    macro_df = pd.DataFrame()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(_fetch_yahoo_chart_raw, sym, '2y', ET): col for sym, col in symbols.items()}
        try:
            for fut in as_completed(futures, timeout=4.0):
                col_name = futures[fut]
                try:
                    m, _ = fut.result(timeout=1.0)
                    if m is not None and not m.empty:
                        s = m['Close'].pct_change(1)
                        s.name = col_name
                        macro_df = macro_df.join(s, how='outer') if not macro_df.empty else s.to_frame()
                except Exception:
                    continue
        except Exception:
            pass
    return macro_df.sort_index() if not macro_df.empty else macro_df

def resolve_naver_us_code_raw(ticker):
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        url = f"https://ac.stock.naver.com/ac?q={quote(ticker)}&target=stock"
        res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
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

@st.cache_data(ttl=86400)
def resolve_naver_us_code(ticker):
    return resolve_naver_us_code_raw(ticker)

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
            res = requests.get(url, headers=naver_headers, timeout=REQ_TIMEOUT)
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
                    res = requests.get(api_url, headers=naver_headers, timeout=REQ_TIMEOUT)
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
                        res = requests.get(y_url, params=params, headers=web_headers, timeout=REQ_TIMEOUT)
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
            res = requests.get(rss_url, headers=web_headers, timeout=REQ_TIMEOUT)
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

def get_realtime_krx(code, fallback_close=0, name_hint=None):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': f'https://m.stock.naver.com/domestic/stock/{code}/total'
    }
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/basic"
        res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
        if res.status_code == 200:
            data = res.json()
            now_p = int(parse_float_safe(data.get('closePrice')))
            if now_p > 0:
                open_p = int(parse_float_safe(data.get('openPrice'), now_p)) or now_p
                high_p = int(parse_float_safe(data.get('highPrice'), now_p)) or now_p
                low_p = int(parse_float_safe(data.get('lowPrice'), now_p)) or now_p
                vol = int(parse_float_safe(data.get('accumulatedTradingVolume'), 0))
                return {
                    'Name': data.get('stockName') or name_hint or code,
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

    for suffix in ['.KS', '.KQ']:
        try:
            url = f"https://query2.finance.yahoo.com/v8/finance/chart/{code}{suffix}?interval=1d&range=1d"
            res = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=REQ_TIMEOUT)
            if res.status_code == 200:
                result = res.json().get('chart', {}).get('result')
                if result:
                    meta = result[0].get('meta', {})
                    now_p = int(round(parse_float_safe(meta.get('regularMarketPrice'))))
                    if now_p > 0:
                        open_p = int(round(parse_float_safe(meta.get('regularMarketOpen'), now_p))) or now_p
                        high_p = int(round(parse_float_safe(meta.get('regularMarketDayHigh'), now_p))) or now_p
                        low_p = int(round(parse_float_safe(meta.get('regularMarketDayLow'), now_p))) or now_p
                        return {
                            'Name': name_hint or meta.get('shortName') or code,
                            'Open': open_p,
                            'High': max(high_p, now_p),
                            'Low': min(low_p, now_p) if low_p > 0 else now_p,
                            'Close': now_p,
                            'Volume': int(meta.get('regularMarketVolume') or 0),
                            'source': 'Yahoo KRX 시세',
                            'session': '정규장'
                        }
        except Exception:
            continue

    p = int(fallback_close)
    return {'Name': name_hint or code, 'Open': p, 'High': p, 'Low': p, 'Close': p, 'Volume': 0, 'source': '기준 종가', 'session': '마감'}

def get_realtime_us(ticker, fallback_close=0.0):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': 'https://m.stock.naver.com/'
    }
    naver_code = resolve_naver_us_code_raw(ticker)
    candidate_codes = [naver_code] if '.' in naver_code else [f"{ticker}.O", f"{ticker}.N", f"{ticker}.A", ticker]
    now_et = datetime.now(ET)
    now_et_t = now_et.time()
    is_regular_clock = (now_et.weekday() < 5) and (time(9, 30) <= now_et_t < time(16, 0))

    for code in dict.fromkeys(candidate_codes):
        try:
            url = f"https://api.stock.naver.com/stock/{code}/basic"
            res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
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
        res = requests.get(url, headers=headers, timeout=REQ_TIMEOUT)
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

def _prepare_feature_frame(df, macro_df, is_us, is_post_close_weekday, today_str, rt_today=None):
    if df is None or len(df) < 80:
        return None

    df = df.copy()
    df['Open'] = np.where(df['Open'] <= 0, df['Close'], df['Open'])
    df['High'] = np.where(df['High'] <= 0, df['Close'], df['High'])
    df['Low'] = np.where(df['Low'] <= 0, df['Close'], df['Low'])

    today_ts = pd.Timestamp(today_str)
    if is_post_close_weekday and rt_today and rt_today.get('Close', 0) > 0:
        df.loc[today_ts] = [rt_today['Open'], rt_today['High'], rt_today['Low'], rt_today['Close'], rt_today['Volume']]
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

    macro_cols = ['M1_Ret', 'M2_Ret', 'M3_Ret', 'M4_Ret'] if is_us else ['M1_Ret', 'M2_Ret', 'M3_Ret']

    for col in macro_cols:
        if macro_df is not None and not macro_df.empty and col in macro_df.columns:
            s = macro_df[col].shift(1) if is_us else macro_df[col]
            df[col] = s.reindex(df.index).ffill().fillna(0.0)
        else:
            df[col] = 0.0

    df['T_Open'] = (df['Open'].shift(-1) - df['Close']) / df['Close']
    df['T_High'] = (df['High'].shift(-1) - df['Close']) / df['Close']
    df['T_Low'] = (df['Low'].shift(-1) - df['Close']) / df['Close']
    df['T_Close'] = (df['Close'].shift(-1) - df['Close']) / df['Close']
    df['T_Up'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df = df.replace([np.inf, -np.inf], np.nan)

    features = [
        'Disp_5', 'Disp_20', 'Disp_60', 'BB_Pos', 'RSI_14', 'ATR_Ratio',
        'Return_1d', 'Return_3d', 'Return_5d', 'Vol_Ratio',
        'HL_Ratio', 'Body_Ratio', 'Upper_Shadow', 'Lower_Shadow', 'DayOfWeek'
    ] + macro_cols

    base_row = df[features].iloc[[-1]].fillna(0).copy()
    for col in macro_cols:
        if macro_df is not None and not macro_df.empty and col in macro_df.columns and not macro_df[col].dropna().empty:
            base_row[col] = float(macro_df[col].dropna().iloc[-1])

    base_close = float(df['Close'].iloc[-1])
    return df, features, base_row, base_close

def train_models_from_df(df, macro_df, is_us, is_post_close_weekday, today_str, rt_today=None):
    """개별 종목 상세 화면용 풀 5모델 정밀 학습"""
    prep = _prepare_feature_frame(df, macro_df, is_us, is_post_close_weekday, today_str, rt_today=rt_today)
    if prep is None:
        return None
    df, features, base_row, base_close = prep

    train_df = df.iloc[:-1].dropna(subset=features + ['T_Open', 'T_High', 'T_Low', 'T_Close', 'T_Up'])
    if len(train_df) < 50:
        return None

    X = train_df[features]
    sample_weights = np.linspace(0.4, 1.6, len(X))

    model_configs = {
        'T_Open': HistGradientBoostingRegressor(loss='absolute_error', max_depth=4, learning_rate=0.07, max_iter=80, early_stopping=False, random_state=42),
        'T_Close': HistGradientBoostingRegressor(loss='absolute_error', max_depth=4, learning_rate=0.07, max_iter=80, early_stopping=False, random_state=42),
        'T_High': HistGradientBoostingRegressor(loss='quantile', quantile=0.82, max_depth=4, learning_rate=0.07, max_iter=80, early_stopping=False, random_state=42),
        'T_Low': HistGradientBoostingRegressor(loss='quantile', quantile=0.18, max_depth=4, learning_rate=0.07, max_iter=80, early_stopping=False, random_state=42),
    }

    preds = {}
    for col, model in model_configs.items():
        model.fit(X, train_df[col], sample_weight=sample_weights)
        preds[col] = float(model.predict(base_row)[0])

    clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.07, max_iter=80, early_stopping=False, random_state=42)
    clf.fit(X, train_df['T_Up'], sample_weight=sample_weights)
    if len(clf.classes_) == 2:
        base_prob_up = float(clf.predict_proba(base_row)[0][1])
    else:
        base_prob_up = float(clf.classes_[0])

    recent_tail = min(60, len(X))
    recent_err = train_df['T_Close'].iloc[-recent_tail:] - model_configs['T_Close'].predict(X.iloc[-recent_tail:])
    mae_pct = float(np.mean(np.abs(recent_err))) * 100.0
    resid_std = max(0.006, float(np.std(recent_err)))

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

    return preds, base_close, mae_pct, macro_summary, base_prob_up, resid_std

def train_fast_batch_model(df, macro_df, is_us, is_post_close_weekday, today_str, rt_today=None, need_intraday=False):
    """TOP 10 일괄 스캔 전용 초고속 모델 학습"""
    prep = _prepare_feature_frame(df, macro_df, is_us, is_post_close_weekday, today_str, rt_today=rt_today)
    if prep is None:
        return None
    df, features, base_row, base_close = prep

    train_df = df.iloc[:-1].dropna(subset=features + ['T_Open', 'T_Close'])
    if len(train_df) < 50:
        return None

    X = train_df[features]
    sample_weights = np.linspace(0.5, 1.5, len(X))

    m_close = HistGradientBoostingRegressor(
        loss='absolute_error', max_depth=3, learning_rate=0.08, max_iter=45, early_stopping=False, random_state=42
    )
    m_close.fit(X, train_df['T_Close'], sample_weight=sample_weights)
    pred_close_ret = float(m_close.predict(base_row)[0])

    if need_intraday:
        m_intra = HistGradientBoostingRegressor(
            loss='absolute_error', max_depth=3, learning_rate=0.08, max_iter=40, early_stopping=False, random_state=42
        )
        m_intra.fit(X, train_df['T_Close'] - train_df['T_Open'], sample_weight=sample_weights)
        pred_intra_ret = float(m_intra.predict(base_row)[0])
        pred_open_ret = pred_close_ret - pred_intra_ret
    else:
        pred_open_ret = 0.0

    recent_tail = min(50, len(X))
    recent_err = train_df['T_Close'].iloc[-recent_tail:] - m_close.predict(X.iloc[-recent_tail:])
    mae_pct = float(np.mean(np.abs(recent_err))) * 100.0
    resid_std = max(0.006, float(np.std(recent_err)))
    base_prob_up = float(np.clip(_normal_cdf(pred_close_ret / resid_std), 0.05, 0.95))

    preds = {'T_Open': pred_open_ret, 'T_Close': pred_close_ret}
    return preds, base_close, mae_pct, base_prob_up, resid_std

@st.cache_resource(ttl=3600)
def build_cached_models(ticker, is_us, session_key, is_post_close_weekday, today_str, cache_ver="v4_fast"):
    df, _ = fetch_ohlcv_history_raw(ticker, is_us=is_us)
    if df is None or len(df) < 80:
        return None
    rt_today = None
    if is_post_close_weekday:
        rt_today = get_realtime_us(ticker, df['Close'].iloc[-1]) if is_us else get_realtime_krx(ticker, df['Close'].iloc[-1])
    macro_df = load_macro_features(is_us=is_us)
    return train_models_from_df(df, macro_df, is_us, is_post_close_weekday, today_str, rt_today=rt_today)

def compute_live_snapshot(ticker, is_us, selected_name_hint, show_krw, use_news_weight):
    now_local, target_date, is_intraday, is_post_close_weekday, progress, _ = get_session_info(is_us)
    session_key = f"{is_us}_{target_date}_{is_post_close_weekday}"
    result = build_cached_models(ticker, is_us, session_key, is_post_close_weekday, now_local.strftime('%Y-%m-%d'), cache_ver="v4_fast")
    if not isinstance(result, (tuple, list)) or len(result) < 4:
        return None

    if len(result) >= 6:
        preds, base_close, mae_pct, macro_summary, base_prob_up, resid_std = result[:6]
    else:
        preds, base_close, mae_pct, macro_summary = result[:4]
        base_prob_up = 0.5
        resid_std = max(0.006, (mae_pct / 100.0) * 1.25)

    usdkrw_rate = get_realtime_usdkrw() if (is_us and show_krw) else None
    rt = (
        get_realtime_us(ticker, fallback_close=base_close)
        if is_us else
        get_realtime_krx(ticker, fallback_close=base_close, name_hint=selected_name_hint)
    )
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

    prob_up_now, prob_down_now, prob_up_prev, prob_down_prev = calc_realtime_probabilities(
        base_close=base_close,
        now_p=rt['Close'],
        pred_close=pred_close,
        rt=rt,
        is_intraday=is_intraday,
        has_extended_quote=has_extended_quote,
        progress=progress,
        news_score=news_score,
        use_news_weight=use_news_weight,
        base_prob_up=base_prob_up,
        resid_std=resid_std,
    )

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
        rows.append({
            "slot": s,
            "price_str": fmt_price(p, is_us, usdkrw_rate),
            "pct_str": f"{((p - base_close)/base_close)*100:+.2f}%"
        })

    return {
        "stock_title": stock_title,
        "close_label": close_label,
        "target_date": target_date,
        "is_intraday": is_intraday,
        "has_extended_quote": has_extended_quote,
        "rt": rt,
        "base_close": base_close,
        "pred_open": pred_open,
        "pred_close": pred_close,
        "pred_high": pred_high,
        "pred_low": pred_low,
        "mae_pct": mae_pct,
        "macro_summary": macro_summary,
        "usdkrw_rate": usdkrw_rate,
        "articles": articles,
        "news_score": news_score,
        "pos_cnt": pos_cnt,
        "neg_cnt": neg_cnt,
        "prob_up_now": prob_up_now,
        "prob_down_now": prob_down_now,
        "prob_up_prev": prob_up_prev,
        "prob_down_prev": prob_down_prev,
        "rows": rows,
        "valid_short_labels": valid_short_labels,
        "valid_prices": valid_prices,
    }

def _badge_cls(val):
    if val > 0.0001:
        return "badge-up"
    elif val < -0.0001:
        return "badge-down"
    return "badge-neutral"

def _render_live_numbers_only(ticker, is_us, selected_name_hint, show_krw, use_news_weight, is_auto=True):
    snap = compute_live_snapshot(ticker, is_us, selected_name_hint, show_krw, use_news_weight)
    if snap is None:
        st.warning(f"`{ticker}` 데이터를 불러올 수 없거나 상장 기간이 너무 짧습니다(80거래일 미만). 종목코드를 다시 확인해주세요.")
        return

    rt = snap["rt"]
    base_close = snap["base_close"]
    pred_open = snap["pred_open"]
    pred_close = snap["pred_close"]
    pred_high = snap["pred_high"]
    pred_low = snap["pred_low"]
    mae_pct = snap["mae_pct"]
    usdkrw_rate = snap["usdkrw_rate"]
    news_score = snap["news_score"]
    pos_cnt = snap["pos_cnt"]
    neg_cnt = snap["neg_cnt"]
    prob_up = snap["prob_up_now"]
    prob_down = snap["prob_down_now"]
    prob_up_prev = snap["prob_up_prev"]
    prob_down_prev = snap["prob_down_prev"]

    now_vs_prev_pct = ((rt['Close'] - base_close) / base_close) * 100
    total_ret_pct = ((pred_close - base_close) / base_close) * 100
    now_kst_str = datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S')
    fx_caption = f" | 적용 환율: 1달러 = {usdkrw_rate:,.2f}원" if usdkrw_rate else ""
    live_badge = "🟢 5초 자동갱신 중 (화면 고정)" if is_auto else "⏸️ 수동 모드"

    if snap["is_intraday"] or snap["has_extended_quote"]:
        prob_basis = "기준: 현재가 대비 장 마감 추가 상승·하락 확률"
        prob_prev_note = f"전일 종가 대비 양전 마감 확률: <b>{prob_up_prev:.1f}%</b> (하락 {prob_down_prev:.1f}%)"
    else:
        prob_basis = "기준: 다음 장 종가 상승·하락 마감 확률 (AI 분류기+매크로+뉴스)"
        prob_prev_note = f"신호 판정: <b>{'상승 우위' if prob_up > 52 else ('하락 우위' if prob_down > 52 else '팽팽 (중립)')}</b>"

    if usdkrw_rate:
        now_krw = int(round(rt['Close'] * usdkrw_rate, -1))
        pred_krw = int(round(pred_close * usdkrw_rate, -1))
        low_krw = int(round(pred_low * usdkrw_rate, -1))
        high_krw = int(round(pred_high * usdkrw_rate, -1))

        open_sub = f"개장시가 {fmt_price(pred_open, True)}" if snap["is_intraday"] else f"전일 {fmt_price(base_close, True)}"
        c1_title = f"현재가 ({rt.get('session', '실시간')})"
        c1_val = fmt_price(rt['Close'], True)
        c1_sub = f"{now_vs_prev_pct:+.2f}% · {now_krw:,}원 ({open_sub})"

        c2_val = fmt_price(pred_close, True)
        c2_sub = f"{total_ret_pct:+.2f}% ({pred_krw:,}원)"

        c3_val = f"{fmt_price(pred_low, True)} ~ {fmt_price(pred_high, True)}"
        c3_sub = f"{low_krw:,}~{high_krw:,}원 (±{mae_pct:.2f}%)"
    else:
        c1_title = "기준 종가 / 현재가"
        c1_val = fmt_price(rt['Close'], is_us)
        c1_sub = f"{now_vs_prev_pct:+.2f}% (기준 {fmt_price(base_close, is_us)})"

        c2_val = fmt_price(pred_close, is_us)
        c2_sub = f"{total_ret_pct:+.2f}%"

        c3_val = f"{fmt_price(pred_low, is_us)} ~ {fmt_price(pred_high, is_us)}"
        c3_sub = f"검증 오차 ±{mae_pct:.2f}%"

    news_label = "호재 우세" if news_score > 0.1 else ("악재 우세" if news_score < -0.1 else "중립")
    news_badge_cls = "badge-up" if news_score > 0.1 else ("badge-down" if news_score < -0.1 else "badge-neutral")

    rows_html = "".join(
        f"<tr><td>{r['slot']}</td><td><b>{r['price_str']}</b></td><td>{r['pct_str']}</td></tr>"
        for r in snap["rows"]
    )

    html_block = f"""
    <h3 style="margin:6px 0 4px 0;">[{snap['stock_title']} ({ticker})] 목표: {snap['close_label']}</h3>
    <div style="font-size:13px;opacity:0.75;margin-bottom:8px;font-variant-numeric:tabular-nums;">
        {live_badge} | 마지막 동기화: {now_kst_str} KST ({rt['source']}){fx_caption} | {snap['macro_summary']}
    </div>
    <div class="prob-box">
        <div class="prob-header">
            <span class="prob-up-text">📈 오를 확률 {prob_up:.1f}%</span>
            <span class="prob-down-text">내릴 확률 {prob_down:.1f}% 📉</span>
        </div>
        <div class="prob-bar-wrap">
            <div class="prob-bar-up" style="width:{prob_up:.1f}%;"></div>
            <div class="prob-bar-down" style="width:{prob_down:.1f}%;"></div>
        </div>
        <div class="prob-sub">
            <span>{prob_basis}</span>
            <span>{prob_prev_note}</span>
        </div>
    </div>
    <div class="live-kpi-grid">
        <div class="live-kpi-card">
            <div class="live-kpi-label">{c1_title}</div>
            <div class="live-kpi-value">{c1_val}</div>
            <span class="live-kpi-badge {_badge_cls(now_vs_prev_pct)}">{c1_sub}</span>
        </div>
        <div class="live-kpi-card">
            <div class="live-kpi-label">장 마감 예측가</div>
            <div class="live-kpi-value">{c2_val}</div>
            <span class="live-kpi-badge {_badge_cls(total_ret_pct)}">{c2_sub}</span>
        </div>
        <div class="live-kpi-card">
            <div class="live-kpi-label">신뢰 변동 범위</div>
            <div class="live-kpi-value" style="font-size:20px;">{c3_val}</div>
            <span class="live-kpi-badge badge-neutral">{c3_sub}</span>
        </div>
        <div class="live-kpi-card">
            <div class="live-kpi-label">실시간 뉴스 심리</div>
            <div class="live-kpi-value">{news_label}</div>
            <span class="live-kpi-badge {news_badge_cls}">호재 {pos_cnt} / 악재 {neg_cnt}</span>
        </div>
    </div>
    <table class="live-slot-table">
        <thead>
            <tr><th>시간대</th><th>예상 주가</th><th>기준가 대비</th></tr>
        </thead>
        <tbody>
            {rows_html}
        </tbody>
    </table>
    """
    st.markdown(html_block, unsafe_allow_html=True)

@st.fragment(run_every=5)
def render_live_numbers_fragment(ticker, is_us, selected_name_hint, show_krw, use_news_weight):
    _render_live_numbers_only(ticker, is_us, selected_name_hint, show_krw, use_news_weight, is_auto=True)

def render_static_chart_and_news(ticker, is_us, selected_name_hint, show_krw, use_news_weight):
    snap = compute_live_snapshot(ticker, is_us, selected_name_hint, show_krw, use_news_weight)
    if snap is None:
        return

    base_close = snap["base_close"]
    pred_low = snap["pred_low"]
    pred_high = snap["pred_high"]
    target_date = snap["target_date"]

    fig, ax = plt.subplots(figsize=(8, 4))
    x_labels = ['Prev Close'] + snap["valid_short_labels"]
    y_vals = [base_close] + snap["valid_prices"]
    x_idx = np.arange(len(x_labels))

    ax.plot(x_idx, y_vals, marker='o', color='#1f6feb', linewidth=2)
    if len(x_idx) > 1:
        ax.fill_between(x_idx[1:], pred_low, pred_high, color='#1f6feb', alpha=0.12)
    ax.axhline(base_close, color='gray', linestyle=':', linewidth=1)
    for idx, val in enumerate(y_vals):
        lbl = f"${val:,.2f}" if is_us else f"{int(val):,}"
        ax.annotate(lbl, (idx, val), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels, rotation=25)
    ax.set_title(f"{ticker} - Forecast Until {target_date.strftime('%Y-%m-%d')} Close")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader(f"실시간 {snap['stock_title']} ({ticker}) 관련 최신 뉴스")
    articles = snap["articles"]
    if articles:
        for art in articles:
            badge = "🟢 [호재]" if art['tag'] == "호재" else ("🔴 [악재]" if art['tag'] == "악재" else "⚪ [중립]")
            st.markdown(f"- {badge} [{art['title']}]({art['link']}) `({art['press']} · {art['time']})`")
    else:
        st.info("현재 불러올 수 있는 최신 뉴스가 없습니다.")

st.title("한·미 주식 AI 장 마감 예측기")

now_kst_init = datetime.now(KST)
default_market_idx = 1 if (now_kst_init.hour >= 18 or now_kst_init.hour < 8) else 0

page_mode = st.radio(
    "화면 모드",
    ["📈 개별 종목 상세 예측", "🏆 다음 장 상승 예측 TOP 10"],
    horizontal=True,
    label_visibility="collapsed",
    key="main_page_mode"
)
st.divider()

if page_mode == "📈 개별 종목 상세 예측":
    market = st.radio(
        "시장 선택",
        ["🇰🇷 국내주식 (KRX 전종목)", "🇺🇸 미국주식 (NASDAQ / NYSE / AMEX 전종목)"],
        index=default_market_idx,
        horizontal=True,
        key="single_market"
    )
    is_us = "미국" in market

    if not is_us:
        krx_items = load_full_krx_universe()
        labels = [x[0] for x in krx_items]
        code_map = {x[0]: (x[1], x[2]) for x in krx_items}
        default_idx = next((i for i, k in enumerate(labels) if "080220" in k), 0)
        st.caption(f"🇰🇷 코스피·코스닥 상장종목 **{len(labels):,}개** 로드 완료 (검색창 클릭 후 종목명 또는 코드 입력)")
        col_search, col_direct = st.columns([3, 1])
        with col_search:
            selected_label = st.selectbox("종목 선택 (전체 검색)", labels, index=default_idx, key="krx_select")
        with col_direct:
            custom_code = st.text_input("코드 직접입력", placeholder="예: 005930", max_chars=6, key="krx_input").strip()
        if len(custom_code) == 6 and custom_code.isdigit():
            ticker = custom_code
            selected_name_hint = custom_code
        else:
            ticker, selected_name_hint = code_map[selected_label]
        show_krw = False
        auto_open_predict = False
    else:
        us_items = load_full_us_universe()
        labels = [x[0] for x in us_items]
        sym_map = {x[0]: (x[1], x[2]) for x in us_items}
        st.caption(f"🇺🇸 미국 증시(NASDAQ·NYSE·AMEX·ETF) 상장종목 **{len(labels):,}개** 로드 완료 (검색창 클릭 후 기업명 또는 티커 입력)")
        col_search, col_direct = st.columns([3, 1])
        with col_search:
            selected_label = st.selectbox("미국 종목 선택 (전체 검색)", labels, index=0, key="us_select")
        with col_direct:
            custom_code = st.text_input("티커 직접입력", placeholder="예: NVDA", max_chars=10, key="us_input").strip().upper()
        if custom_code:
            ticker = custom_code
            selected_name_hint = US_PRIORITY.get(custom_code, custom_code)
        else:
            ticker, selected_name_hint = sym_map[selected_label]
        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            show_krw = st.checkbox("달러($)를 한국돈(원)으로 자동 환산 표시", value=True, key="us_show_krw")
        with c_opt2:
            auto_open_predict = st.checkbox("미장 개장 정각(09:30 ET) 자동 예측 시작", value=True, key="us_auto_open")

    c_live1, c_live2 = st.columns(2)
    with c_live1:
        use_news_weight = st.checkbox("실시간 뉴스 호재/악재 점수 반영 (±1.2%)", value=True, key="use_news")
    with c_live2:
        auto_live_refresh = st.checkbox("🔄 실시간 시세·확률 자동 갱신 (5초마다)", value=True, key="auto_refresh")

    if is_us and auto_open_predict:
        now_local, target_date, _, _, _, _ = get_session_info(True)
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

    if auto_live_refresh:
        render_live_numbers_fragment(ticker, is_us, selected_name_hint, show_krw, use_news_weight)
    else:
        _render_live_numbers_only(ticker, is_us, selected_name_hint, show_krw, use_news_weight, is_auto=False)

    render_static_chart_and_news(ticker, is_us, selected_name_hint, show_krw, use_news_weight)

else:
    st.subheader("AI 통계 기반 전종목 고속 스크리닝 & 상승 예측 TOP 10")
    st.caption("전체 상장 종목의 수급·거래대금·모멘텀을 1차 고속 스크리닝한 뒤, 병렬 AI 머신러닝으로 TOP 10을 산출합니다.")

    scan_market = st.radio(
        "스캔 시장 선택",
        ["🇰🇷 국내주식 전체 (코스피·코스닥)", "🇺🇸 미국주식 전체 (NASDAQ·NYSE·AMEX)"],
        index=default_market_idx,
        horizontal=True,
        key="scan_market"
    )
    scan_is_us = "미국" in scan_market

    scan_scope = st.selectbox(
        "전종목 스캔 깊이 선택",
        [
            "⚡ 전종목 1차 스크리닝 → 유망 60종목 초고속 AI 분석 (추천)",
            "🔥 전종목 1차 스크리닝 → 유망 100종목 정밀 AI 분석",
            "🎯 핵심 대표 30종목 즉시 AI 분석"
        ],
        index=0,
        key="scan_scope"
    )

    s_now_local, s_target_date, s_is_intraday, s_is_post_close, s_progress, _ = get_session_info(scan_is_us)

    if scan_is_us:
        s_close_kst = datetime.combine(s_target_date, time(16, 0), tzinfo=ET).astimezone(KST)
        target_desc = f"{s_target_date.strftime('%Y-%m-%d')} 16:00 ET (한국 {s_close_kst.strftime('%m-%d %H:%M')}) 장 마감"
        scan_krw = st.checkbox("TOP 10 가격에 원화(₩) 환산 함께 표시", value=True, key="scan_show_krw")
    else:
        target_desc = f"{s_target_date.strftime('%Y-%m-%d')} 15:30 KST 장 마감"
        scan_krw = False

    st.info(f"📅 예측 목표 시점: **{target_desc}**")

    if st.button("🚀 전종목 초고속 AI 분석 & TOP 10 산출", type="primary", use_container_width=True, key="btn_run_top10"):
        t_start = datetime.now()
        today_str = s_now_local.strftime('%Y-%m-%d')
        target_n = 100 if "100종목" in scan_scope else (30 if "30종목" in scan_scope else 60)

        prog_bar = st.progress(5, text="1단계: 매크로 시장 지표 로딩 중...")
        macro_df = load_macro_features(is_us=scan_is_us)

        prog_bar.progress(20, text="2단계: 전종목 유망 후보군 고속 추출 중...")
        if scan_is_us:
            if target_n == 30:
                universe_list = [(alias, sym, None) for sym, alias in list(US_PRIORITY.items())[:30]]
                total_listed_cnt = 9800
            else:
                universe_list, total_listed_cnt = get_us_market_wide_candidates(limit=target_n)
        else:
            if target_n == 30:
                universe_list = [(name, code, None) for name, code in list(KRX_PRIORITY.items())[:30]]
                total_listed_cnt = 2600
            else:
                universe_list, total_listed_cnt = get_live_krx_screening_pool(limit=target_n)

        total_cnt = len(universe_list)
        prog_bar.progress(30, text=f"3단계: 선별된 {total_cnt}종목 병렬 시세 수집 & AI 학습 중... (0/{total_cnt})")

        def fetch_and_predict_worker(item):
            name, tk, pre_rt = item
            try:
                df, meta = fetch_ohlcv_history_raw(tk, is_us=scan_is_us, range_str='2y', count_krx=500)
                if df is None or len(df) < 80:
                    return None
                fallback_c = float(df['Close'].iloc[-1])

                if pre_rt is not None and pre_rt.get('Close', 0) > 0:
                    rt = pre_rt
                elif scan_is_us:
                    mp = parse_float_safe(meta.get('regularMarketPrice'))
                    if mp > 0:
                        op = parse_float_safe(meta.get('regularMarketOpen'), mp) or mp
                        hi = parse_float_safe(meta.get('regularMarketDayHigh'), mp) or mp
                        lo = parse_float_safe(meta.get('regularMarketDayLow'), mp) or mp
                        rt = {
                            'Name': name, 'Open': op, 'High': max(hi, mp),
                            'Low': min(lo, mp) if lo > 0 else mp, 'Close': mp,
                            'Volume': int(meta.get('regularMarketVolume') or 0),
                            'source': 'Yahoo 실시간', 'session': '정규장'
                        }
                    else:
                        rt = get_realtime_us(tk, fallback_close=fallback_c)
                else:
                    rt = get_realtime_krx(tk, fallback_close=fallback_c, name_hint=name)

                now_p = rt['Close'] if rt['Close'] > 0 else fallback_c
                has_ext = scan_is_us and (not s_is_intraday) and (abs(now_p - fallback_c) > 1e-4)
                need_intra = s_is_intraday or has_ext

                res = train_fast_batch_model(
                    df, macro_df, scan_is_us, s_is_post_close, today_str, rt_today=rt, need_intraday=need_intra
                )
                if res is None:
                    return None
                preds, base_close, mae_pct, base_prob_up, resid_std = res

                if s_is_intraday:
                    rem_ret = (preds['T_Close'] - preds['T_Open']) * (1.0 - s_progress)
                    pred_close = round_price(now_p * (1.0 + rem_ret), scan_is_us)
                elif has_ext:
                    intraday_delta = preds['T_Close'] - preds['T_Open']
                    pred_close = round_price(now_p * (1.0 + intraday_delta), True)
                else:
                    pred_close = round_price(base_close * (1.0 + preds['T_Close']), scan_is_us)

                prob_up_now, prob_down_now, _, _ = calc_realtime_probabilities(
                    base_close=base_close,
                    now_p=now_p,
                    pred_close=pred_close,
                    rt=rt,
                    is_intraday=s_is_intraday,
                    has_extended_quote=has_ext,
                    progress=s_progress,
                    news_score=0.0,
                    use_news_weight=False,
                    base_prob_up=base_prob_up,
                    resid_std=resid_std,
                )

                exp_ret_now = ((pred_close - now_p) / now_p) * 100
                return {
                    'name': name,
                    'ticker': tk,
                    'base_close': base_close,
                    'now_p': now_p,
                    'pred_close': pred_close,
                    'exp_ret_now': exp_ret_now,
                    'prob_up': prob_up_now,
                    'prob_down': prob_down_now,
                    'mae_pct': mae_pct,
                }
            except Exception:
                return None

        results = []
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(fetch_and_predict_worker, item) for item in universe_list]
            try:
                for fut in as_completed(futures, timeout=15.0):
                    done_cnt += 1
                    try:
                        r = fut.result(timeout=1.5)
                        if r is not None:
                            results.append(r)
                    except Exception:
                        pass
                    if done_cnt % 4 == 0 or done_cnt == total_cnt:
                        pct_val = min(99, 30 + int((done_cnt / max(1, total_cnt)) * 69))
                        prog_bar.progress(
                            pct_val,
                            text=f"3단계: 전체 {total_listed_cnt:,}개 중 {total_cnt}종목 병렬 분석 중... ({done_cnt}/{total_cnt})"
                        )
            except Exception:
                pass

        prog_bar.empty()
        elapsed_sec = (datetime.now() - t_start).total_seconds()
        results.sort(key=lambda x: x['exp_ret_now'], reverse=True)
        st.session_state["top10_saved"] = {
            "is_us": scan_is_us,
            "top10": results[:10],
            "scanned_cnt": len(results),
            "total_listed_cnt": total_listed_cnt,
            "elapsed_sec": elapsed_sec,
            "updated_at": datetime.now(KST).strftime('%H:%M:%S')
        }

    saved = st.session_state.get("top10_saved")
    if saved and saved["is_us"] == scan_is_us:
        top10_list = saved["top10"]
        scanned_cnt = saved["scanned_cnt"]
        total_listed_cnt = saved.get("total_listed_cnt", scanned_cnt)
        elapsed_sec = saved.get("elapsed_sec", 0.0)

        if not top10_list:
            st.error("데이터를 불러오지 못했습니다. 잠시 후 다시 버튼을 눌러주세요.")
        else:
            scan_usdkrw = get_realtime_usdkrw() if (scan_is_us and scan_krw) else None
            st.success(f"전체 {total_listed_cnt:,}개 상장사 스크리닝 → {scanned_cnt}개 AI 분석 완료 ({elapsed_sec:.1f}초 소요 · {saved['updated_at']} KST)")

            table_rows = []
            for rank, item in enumerate(top10_list, start=1):
                table_rows.append({
                    "순위": f"{rank}위",
                    "종목명 (티커)": f"{item['name']} ({item['ticker']})",
                    "현재가 (장외포함)": fmt_price(item['now_p'], scan_is_us, scan_usdkrw),
                    "마감 예측가": fmt_price(item['pred_close'], scan_is_us, scan_usdkrw),
                    "오를 확률": f"{item.get('prob_up', 50.0):.1f}%",
                    "현재가 대비": f"{item['exp_ret_now']:+.2f}%",
                    "오차범위": f"±{item['mae_pct']:.2f}%"
                })

            st.table(pd.DataFrame(table_rows))

            top5 = top10_list[:5][::-1]
            fig_rank, ax_rank = plt.subplots(figsize=(7, 3.2))
            names_5 = [f"{x['name']} ({x['ticker']})" for x in top5]
            rets_5 = [x['exp_ret_now'] for x in top5]
            colors_5 = ['#d9534f' if r > 0 else '#1f6feb' for r in rets_5]

            bars = ax_rank.barh(names_5, rets_5, color=colors_5, height=0.55)
            ax_rank.axvline(0, color='gray', linewidth=0.8)
            for bar, val in zip(bars, rets_5):
                ax_rank.annotate(
                    f"{val:+.2f}%",
                    xy=(val, bar.get_y() + bar.get_height() / 2),
                    xytext=(4 if val >= 0 else -4, 0),
                    textcoords="offset points",
                    ha='left' if val >= 0 else 'right',
                    va='center',
                    fontsize=9,
                    fontweight='bold'
                )
            ax_rank.set_title("TOP 5 Expected Return Until Market Close (%)")
            ax_rank.grid(True, axis='x', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_rank)
            plt.close(fig_rank)
