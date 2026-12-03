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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="국내주식 장 마감 & 실시간 뉴스 예측기", layout="centered")
KST = ZoneInfo('Asia/Seoul')

POS_WORDS = [
    '수주', '최대 실적', '최대실적', '호실적', '급등', '상승', '신고가', '공급계약',
    '흑자', '성장', '돌파', '강세', '기대', '상향', '수혜', '개발', '양산', '특허', '상한가'
]
NEG_WORDS = [
    '적자', '하락', '급락', '약세', '우려', '유상증자', '전환사채', '피크아웃',
    '둔화', '축소', '하향', '소송', '제재', '이탈', '손실', '부진', '매도', '하한가'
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

def fetch_realtime_news(stock_name, limit=8):
    """구글 뉴스 RSS로 종목 관련 실시간 뉴스 수집 및 호재/악재 점수 산출"""
    query = quote(f"{stock_name} 주가 OR {stock_name} 실적")
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=ko&gl=KR&ceid=KR:ko"
    articles = []
    pos_hits, neg_hits = 0, 0

    try:
        res = requests.get(rss_url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8)
        if res.status_code == 200:
            root = ET.fromstring(res.content)
            for item in root.findall('.//item')[:limit]:
                raw_title = item.findtext('title', '').strip()
                link = item.findtext('link', '').strip()
                pub_raw = item.findtext('pubDate', '').strip()

                if ' - ' in raw_title:
                    title, press = raw_title.rsplit(' - ', 1)
                else:
                    title, press = raw_title, '언론사'

                try:
                    dt_kst = parsedate_to_datetime(pub_raw).astimezone(KST)
                    time_str = dt_kst.strftime('%m-%d %H:%M')
                except Exception:
                    time_str = ''

                p_cnt = sum(1 for w in POS_WORDS if w in title)
                n_cnt = sum(1 for w in NEG_WORDS if w in title)
                pos_hits += p_cnt
                neg_hits += n_cnt

                if p_cnt > n_cnt:
                    tag = "호재"
                elif n_cnt > p_cnt:
                    tag = "악재"
                else:
                    tag = "중립"

                articles.append({
                    'title': title,
                    'press': press,
                    'time': time_str,
                    'link': link,
                    'tag': tag
                })
    except Exception:
        pass

    total_hits = pos_hits + neg_hits
    sentiment_score = (pos_hits - neg_hits) / total_hits if total_hits > 0 else 0.0
    return articles, sentiment_score, pos_hits, neg_hits

def parse_price_num(val, default=0):
    if val is None:
        return default
    s = str(val).replace(',', '').strip()
    try:
        return int(float(s))
    except ValueError:
        return default

def get_realtime_stock(code, fallback_row=None):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': f'https://m.stock.naver.com/domestic/stock/{code}/total'
    }
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/basic"
        res = requests.get(url, headers=headers, timeout=8)
        if res.status_code == 200:
            data = res.json()
            now_p = parse_price_num(data.get('closePrice'))
            if now_p > 0:
                open_p = parse_price_num(data.get('openPrice'), now_p) or now_p
                high_p = parse_price_num(data.get('highPrice'), now_p) or now_p
                low_p = parse_price_num(data.get('lowPrice'), now_p) or now_p
                vol = parse_price_num(data.get('accumulatedTradingVolume'), 0)
                name = data.get('stockName', code)
                return {
                    'Name': name,
                    'Open': open_p,
                    'High': max(high_p, now_p),
                    'Low': min(low_p, now_p) if low_p > 0 else now_p,
                    'Close': now_p,
                    'Volume': vol,
                    'source': '실시간 API'
                }
    except Exception:
        pass

    now_p = int(fallback_row['Close'])
    open_p = int(fallback_row['Open']) if fallback_row['Open'] > 0 else now_p
    high_p = int(fallback_row['High']) if fallback_row['High'] > 0 else now_p
    low_p = int(fallback_row['Low']) if fallback_row['Low'] > 0 else now_p
    return {
        'Name': code,
        'Open': open_p,
        'High': max(high_p, now_p),
        'Low': min(low_p, now_p),
        'Close': now_p,
        'Volume': int(fallback_row['Volume']),
        'source': 'FDR 최신 종가'
    }

def get_target_closing_session(now_kst):
    d = now_kst.date()
    t = now_kst.time()
    if d.weekday() < 5 and t < time(15, 30):
        target_date = d
    else:
        target_date = d + timedelta(days=1)
        while target_date.weekday() >= 5:
            target_date += timedelta(days=1)

    is_intraday = (target_date == d) and (time(9, 0) <= t < time(15, 30))
    if is_intraday:
        elapsed_min = (now_kst.hour * 60 + now_kst.minute) - (9 * 60)
        progress = float(np.clip(elapsed_min / 390.0, 0.0, 1.0))
    else:
        progress = 0.0
    return target_date, is_intraday, progress

def round_krx_tick(price):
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

st.title("국내주식 장 마감 & 실시간 뉴스 예측기")

stock_map = load_krx_list()
labels = list(stock_map.keys())
default_idx = next((i for i, k in enumerate(labels) if "080220" in k), 0)

col_search, col_direct = st.columns([3, 1])
with col_search:
    selected_label = st.selectbox("종목 검색 (이름 또는 코드 입력)", labels, index=default_idx)
with col_direct:
    custom_code = st.text_input("코드 직접입력", placeholder="예: 005930", max_chars=6)

use_news_weight = st.checkbox("실시간 뉴스 호재/악재 점수 예측가에 반영 (최대 ±1.2% 보정)", value=True)

ticker = custom_code.strip() if len(custom_code.strip()) == 6 and custom_code.strip().isdigit() else stock_map[selected_label]
selected_name_hint = selected_label.split(" (")[0] if not custom_code.strip() else ticker

st.button("실시간 시세 · 뉴스 반영 & 마감가 재계산", type="primary", use_container_width=True)

now_kst = datetime.now(KST)
target_date, is_intraday, progress = get_target_closing_session(now_kst)

with st.spinner("실시간 주가 데이터와 최신 뉴스를 분석 중입니다..."):
    df = fdr.DataReader(ticker, '2023-01-01')[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df = df[df['Close'] > 0].copy()

    if len(df) < 80:
        st.warning("상장 기간이 짧아(80거래일 미만) 예측을 수행할 수 없습니다. 다른 종목을 선택해주세요.")
        st.stop()

    df['Open'] = np.where(df['Open'] <= 0, df['Close'], df['Open'])
    df['High'] = np.where(df['High'] <= 0, df['Close'], df['High'])
    df['Low'] = np.where(df['Low'] <= 0, df['Close'], df['Low'])

    rt = get_realtime_stock(ticker, fallback_row=df.iloc[-1])
    stock_title = rt['Name'] if rt['Name'] != ticker else selected_name_hint

    # 실시간 뉴스 수집 및 감성 점수 계산
    articles, news_score, pos_cnt, neg_cnt = fetch_realtime_news(stock_title, limit=8)

    today_ts = pd.Timestamp(now_kst.strftime('%Y-%m-%d'))
    if now_kst.weekday() < 5:
        df.loc[today_ts] = [rt['Open'], rt['High'], rt['Low'], rt['Close'], rt['Volume']]
    df = df.sort_index()

    df['MA5'] = df['Close'].rolling(5).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['MA60'] = df['Close'].rolling(60).mean()
    df['Return_1d'] = df['Close'].pct_change(1)
    df['Return_5d'] = df['Close'].pct_change(5)
    df['Vol_Change'] = df['Volume'].pct_change(1)
    df['HL_Ratio'] = (df['High'] - df['Low']) / df['Close']
    df['Body_Ratio'] = (df['Close'] - df['Open']) / df['Open']

    df['T_Open'] = (df['Open'].shift(-1) - df['Close']) / df['Close']
    df['T_High'] = (df['High'].shift(-1) - df['Close']) / df['Close']
    df['T_Low'] = (df['Low'].shift(-1) - df['Close']) / df['Close']
    df['T_Close'] = (df['Close'].shift(-1) - df['Close']) / df['Close']
    df = df.replace([np.inf, -np.inf], np.nan)

    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA20', 'MA60',
                'Return_1d', 'Return_5d', 'Vol_Change', 'HL_Ratio', 'Body_Ratio']

    if is_intraday and len(df) >= 2:
        base_row = df[features].iloc[[-2]].fillna(0)
        base_close = float(df['Close'].iloc[-2])
        train_df = df.iloc[:-2].dropna(subset=features + ['T_Open', 'T_High', 'T_Low', 'T_Close'])
    else:
        base_row = df[features].iloc[[-1]].fillna(0)
        base_close = float(df['Close'].iloc[-1])
        train_df = df.iloc[:-1].dropna(subset=features + ['T_Open', 'T_High', 'T_Low', 'T_Close'])

    X = train_df[features]
    split = int(len(X) * 0.85)
    val_m = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    val_m.fit(X.iloc[:split], train_df['T_Close'].iloc[:split])
    mae_pct = mean_absolute_error(train_df['T_Close'].iloc[split:], val_m.predict(X.iloc[split:])) * 100

    preds = {}
    for col in ['T_Open', 'T_High', 'T_Low', 'T_Close']:
        m = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
        m.fit(X, train_df[col])
        preds[col] = float(m.predict(base_row)[0])

    # 뉴스 심리 보정치 적용 (체크 시 최대 ±1.2% 반영)
    news_adj = (news_score * 0.012) if use_news_weight else 0.0

    if is_intraday:
        pred_open = rt['Open']
        rem_ret = (preds['T_Close'] + news_adj) * (1.0 - progress)
        pred_close = round_krx_tick(rt['Close'] * (1.0 + rem_ret))
        pred_high = max(rt['High'], round_krx_tick(base_close * (1.0 + preds['T_High'] + max(0, news_adj))))
        pred_low = min(rt['Low'], round_krx_tick(base_close * (1.0 + preds['T_Low'] + min(0, news_adj))))
    else:
        pred_open = round_krx_tick(base_close * (1.0 + preds['T_Open'] + news_adj * 0.5))
        pred_close = round_krx_tick(base_close * (1.0 + preds['T_Close'] + news_adj))
        pred_high = max(pred_open, pred_close, round_krx_tick(base_close * (1.0 + preds['T_High'] + max(0, news_adj))))
        pred_low = min(pred_open, pred_close, round_krx_tick(base_close * (1.0 + preds['T_Low'] + min(0, news_adj))))

    slots = ['09:00 (시가)', '10:00', '11:00', '12:00', '13:00', '14:00', '15:00', '15:30 (마감)']
    weights = [0.0, 0.25, 0.40, 0.50, 0.62, 0.78, 0.92, 1.0]
    start_p = rt['Close'] if is_intraday else pred_open

    rows = []
    valid_slots, valid_prices = [], []
    for s, w in zip(slots, weights):
        if is_intraday and w < progress:
            continue
        adj_w = (w - progress) / max(1e-6, (1.0 - progress)) if is_intraday else w
        p = round_krx_tick(start_p + (pred_close - start_p) * adj_w)
        valid_slots.append(s)
        valid_prices.append(p)
        rows.append({"시간대": s, "예상 주가": f"{p:,}원", "기준가 대비": f"{((p - base_close)/base_close)*100:+.2f}%"})

total_ret_pct = ((pred_close - base_close) / base_close) * 100
target_str = target_date.strftime('%Y-%m-%d')

st.subheader(f"[{stock_title} ({ticker})] 목표: {target_str} 15:30 장 마감")
st.caption(f"조회 시각: {now_kst.strftime('%Y-%m-%d %H:%M:%S')} KST ({rt['source']})")

c1, c2, c3, c4 = st.columns(4)
c1.metric("기준 종가 / 현재가", f"{rt['Close']:,}원", f"기준 {int(base_close):,}원")
c2.metric("15:30 마감 예측가", f"{pred_close:,}원", f"{total_ret_pct:+.2f}%")
c3.metric("예상 변동 범위", f"{pred_low:,}~{pred_high:,}", f"오차 ±{mae_pct:.2f}%")
news_label = "호재 우세" if news_score > 0.1 else ("악재 우세" if news_score < -0.1 else "중립")
c4.metric("실시간 뉴스 심리", news_label, f"호재 {pos_cnt} / 악재 {neg_cnt}")

st.table(pd.DataFrame(rows))

fig, ax = plt.subplots(figsize=(8, 4))
x_labels = ['Prev Close'] + [s.split()[0] for s in valid_slots]
y_vals = [base_close] + valid_prices
x_idx = np.arange(len(x_labels))

ax.plot(x_idx, y_vals, marker='o', color='#1f6feb', linewidth=2)
ax.fill_between(x_idx[1:], pred_low, pred_high, color='#1f6feb', alpha=0.12)
ax.axhline(base_close, color='gray', linestyle=':', linewidth=1)
for idx, val in enumerate(y_vals):
    ax.annotate(f"{int(val):,}", (idx, val), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)
ax.set_xticks(x_idx)
ax.set_xticklabels(x_labels, rotation=25)
ax.set_title(f"{ticker} - Forecast Until {target_str} 15:30")
ax.grid(True, alpha=0.3)
plt.tight_layout()
st.pyplot(fig)

st.divider()
st.subheader(f"실시간 {stock_title} 관련 최신 뉴스")
if articles:
    for art in articles:
        badge = "🟢 [호재]" if art['tag'] == "호재" else ("🔴 [악재]" if art['tag'] == "악재" else "⚪ [중립]")
        st.markdown(f"- {badge} [{art['title']}]({art['link']}) `({art['press']} · {art['time']})`")
else:
    st.info("현재 불러올 수 있는 최신 뉴스가 없습니다.")
