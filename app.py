import streamlit as st
import FinanceDataReader as fdr
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="국내주식 장 마감 예측기", layout="centered")
KST = ZoneInfo('Asia/Seoul')

@st.cache_data(ttl=86400)
def load_krx_list():
    """코스피·코스닥 전체 종목 목록 불러오기 (24시간 캐시)"""
    try:
        krx = fdr.StockListing('KRX')
        krx = krx[krx['Code'].str.len() == 6].copy()
        krx['label'] = krx['Name'] + " (" + krx['Code'] + ")"
        return dict(zip(krx['label'], krx['Code']))
    except Exception:
        # 목록 조회 지연 시 기본 주요 종목 제공
        return {
            "제주반도체 (080220)": "080220",
            "삼성전자 (005930)": "005930",
            "SK하이닉스 (000660)": "000660",
            "한미반도체 (042700)": "042700",
            "리노공업 (058470)": "058470",
            "HPSP (403870)": "403870"
        }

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
    """국내 증시(코스피·코스닥) 가격대별 호가 단위 반올림"""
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

st.title("국내주식 장 마감(15:30) 실시간 예측기")

stock_map = load_krx_list()
labels = list(stock_map.keys())
default_idx = next((i for i, k in enumerate(labels) if "080220" in k), 0)

col_search, col_direct = st.columns([3, 1])
with col_search:
    selected_label = st.selectbox("종목 검색 (이름 또는 코드 입력)", labels, index=default_idx)
with col_direct:
    custom_code = st.text_input("코드 직접입력", placeholder="예: 005930", max_chars=6)

ticker = custom_code.strip() if len(custom_code.strip()) == 6 and custom_code.strip().isdigit() else stock_map[selected_label]
display_title = f"종목코드 {ticker}" if custom_code.strip() else selected_label

st.button("실시간 시세 반영 & 15:30 마감가 재계산", type="primary", use_container_width=True)

now_kst = datetime.now(KST)
target_date, is_intraday, progress = get_target_closing_session(now_kst)

with st.spinner(f"{display_title} 데이터 분석 중..."):
    df = fdr.DataReader(ticker, '2023-01-01')[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df = df[df['Close'] > 0].copy()

    if len(df) < 80:
        st.warning("상장 기간이 너무 짧아(80거래일 미만) 머신러닝 예측을 수행할 수 없습니다. 다른 종목을 선택해주세요.")
        st.stop()

    df['Open'] = np.where(df['Open'] <= 0, df['Close'], df['Open'])
    df['High'] = np.where(df['High'] <= 0, df['Close'], df['High'])
    df['Low'] = np.where(df['Low'] <= 0, df['Close'], df['Low'])

    rt = get_realtime_stock(ticker, fallback_row=df.iloc[-1])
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

    if is_intraday:
        pred_open = rt['Open']
        pred_close = round_krx_tick(rt['Close'] * (1.0 + preds['T_Close'] * (1.0 - progress)))
        pred_high = max(rt['High'], round_krx_tick(base_close * (1.0 + preds['T_High'])))
        pred_low = min(rt['Low'], round_krx_tick(base_close * (1.0 + preds['T_Low'])))
    else:
        pred_open = round_krx_tick(base_close * (1.0 + preds['T_Open']))
        pred_close = round_krx_tick(base_close * (1.0 + preds['T_Close']))
        pred_high = max(pred_open, pred_close, round_krx_tick(base_close * (1.0 + preds['T_High'])))
        pred_low = min(pred_open, pred_close, round_krx_tick(base_close * (1.0 + preds['T_Low'])))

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
stock_title = rt['Name'] if rt['Name'] != ticker else display_title

st.subheader(f"[{stock_title}] 목표: {target_str} 15:30 장 마감")
st.caption(f"조회 시각: {now_kst.strftime('%Y-%m-%d %H:%M:%S')} KST ({rt['source']})")

c1, c2, c3 = st.columns(3)
c1.metric("기준 종가 / 현재가", f"{rt['Close']:,}원", f"기준 {int(base_close):,}원")
c2.metric("15:30 마감 예측가", f"{pred_close:,}원", f"{total_ret_pct:+.2f}%")
c3.metric("예상 변동 범위", f"{pred_low:,}~{pred_high:,}", f"오차 ±{mae_pct:.2f}%")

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
