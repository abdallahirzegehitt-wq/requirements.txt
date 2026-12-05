import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import plotly.graph_objects as go
import time
from datetime import datetime

# إعدادات الصفحة
st.set_page_config(page_title="Quant Laplace - Global Markets", layout="wide", page_icon="📈")

# ---------------------------------------------------------
# 1. الرياضيات: نموذج توزيع لابلاس (Laplace Tail-Probability)
# ---------------------------------------------------------
def fit_laplace(returns):
    """حساب معاملات توزيع لابلاس (mu و b) باستخدام MLE"""
    if len(returns) < 20:
        return None, None
    mu = np.median(returns)
    b = np.mean(np.abs(returns - mu))
    if b == 0:
        b = 1e-8
    return mu, b

def laplace_prob_up(spot, target, mu, b):
    """حساب احتمالية وصول السعر للهدف (P(R >= k)) لكلا الذيلين"""
    k = np.log(target / spot)
    if k >= mu:
        return 0.5 * np.exp(-(k - mu) / b)
    else:
        return 1.0 - 0.5 * np.exp(-(mu - k) / b)

# ---------------------------------------------------------
# 2. جلب البيانات العالمية (كريبتو، ذهب، فوركس، مؤشرات)
# ---------------------------------------------------------
@st.cache_data(ttl=60)
def fetch_data(market_type, symbol, interval="15m", limit=1000):
    try:
        if market_type == "Crypto (Bybit)":
            # تحويل الإطار الزمني لصيغة Bybit V5
            bybit_interval_map = {
                "1m": "1", "3m": "3", "5m": "5", "15m": "15", "30m": "30",
                "1h": "60", "2h": "120", "4h": "240", "1d": "D"
            }
            b_interval = bybit_interval_map.get(interval, "15")
            
            url = "https://api.bybit.com/v5/market/kline"
            params = {
                "category": "spot",
                "symbol": symbol.upper(),
                "interval": b_interval,
                "limit": min(limit, 1000)
            }
            res = requests.get(url, params=params, timeout=10).json()
            
            # إذا نجح الطلب من Bybit
            if res.get("retCode") == 0 and res.get("result", {}).get("list"):
                raw_list = res["result"]["list"]
                # Bybit تُرجع البيانات مرتبة من الأحدث للأقدم، لذا نعكسها
                df = pd.DataFrame(raw_list, columns=[
                    "timestamp", "open", "high", "low", "close", "volume", "turnover"
                ])
                df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="ms")
                df["price"] = df["close"].astype(float)
                return df[["timestamp", "price"]].sort_values("timestamp").reset_index(drop=True), None
            
            # خط دفاع احتياطي: إذا حُظر السيرفر أو لم يُعثر على الرمز، نستخدم Yahoo Finance تلقائياً
            yf_sym = symbol.upper().replace("USDT", "-USD") if symbol.upper().endswith("USDT") else symbol.upper()
            period_map = {"1m": "5d", "5m": "1mo", "15m": "1mo", "1h": "3mo", "1d": "2y"}
            ticker = yf.Ticker(yf_sym)
            df = ticker.history(period=period_map.get(interval, "1mo"), interval=interval)
            if not df.empty:
                df = df.reset_index()
                time_col = "Datetime" if "Datetime" in df.columns else "Date"
                df["timestamp"] = pd.to_datetime(df[time_col])
                df["price"] = df["Close"].astype(float)
                return df[["timestamp", "price"]].dropna().sort_values("timestamp").reset_index(drop=True), None
                
            return None, f"تعذر جلب البيانات من Bybit: {res.get('retMsg', 'خطأ غير معروف')}"

        else:
            # الذهب، الفوركس، والمؤشرات عبر Yahoo Finance المجاني
            period_map = {"1m": "5d", "5m": "1mo", "15m": "1mo", "1h": "3mo", "1d": "2y"}
            period = period_map.get(interval, "1mo")
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            if df.empty:
                return None, "لم يتم العثور على بيانات لهذا الرمز. تأكد من كتابته بشكل صحيح."
            df = df.reset_index()
            time_col = "Datetime" if "Datetime" in df.columns else "Date"
            df["timestamp"] = pd.to_datetime(df[time_col])
            df["price"] = df["Close"].astype(float)
            return df[["timestamp", "price"]].dropna().sort_values("timestamp").reset_index(drop=True), None

    except Exception as e:
        return None, str(e)


# ---------------------------------------------------------
# 3. محرك الاختبار الخلفي (Backtest Engine)
# ---------------------------------------------------------
def run_backtest(df, window, horizon, target_pct, edge_thresh, stake_frac, max_stake, fee_pct, initial_bankroll=1000.0):
    prices = df["price"].values
    timestamps = df["timestamp"].values
    n = len(prices)
    
    # حساب العوائد اللوغاريتمية للأفق المحدد
    log_returns = np.log(prices[horizon:] / prices[:-horizon])
    
    results = {"naive": [], "realistic": []}
    bankroll = {"naive": initial_bankroll, "realistic": initial_bankroll}
    
    np.random.seed(42) # لتثبيت الضوضاء العشوائية للمقارنة العادلة
    
    for t in range(window + horizon, n - horizon):
        # نافذة تاريخية صارمة بدون استشراف للمستقبل (No Lookahead)
        hist_returns = log_returns[t - window - horizon : t - horizon]
        mu, b = fit_laplace(hist_returns)
        if mu is None:
            continue
            
        spot = prices[t]
        target = spot * (1 + target_pct / 100.0)
        model_p_up = laplace_prob_up(spot, target, mu, b)
        
        # السعر الفعلي المستقبلي (Ground Truth)
        actual_future_price = prices[t + horizon]
        won = actual_future_price >= target
        
        # تسعير السوق في السيناريوهين
        noise = np.random.normal(0, 0.04)
        market_prices = {
            "naive": 0.50,
            "realistic": np.clip(0.50 + (model_p_up - 0.50) * 0.85 + noise, 0.05, 0.95)
        }
        
        for mode in ["naive", "realistic"]:
            if bankroll[mode] <= 0:
                continue
            mkt_p = market_prices[mode]
            edge = model_p_up - mkt_p
            
            # الدخول فقط عند تجاوز حد الأفضلية (Edge)
            if edge > edge_thresh:
                stake = min(bankroll[mode] * stake_frac, max_stake)
                fee = stake * (fee_pct / 100.0)
                
                if won:
                    # ربح عقد ثنائي / خيار بناءً على سعر السوق
                    payout = stake * ((1.0 - mkt_p) / mkt_p)
                    pnl = payout - fee
                else:
                    pnl = -stake - fee
                    
                bankroll[mode] = max(0.0, bankroll[mode] + pnl)
                results[mode].append({
                    "timestamp": timestamps[t],
                    "spot": round(spot, 4),
                    "target": round(target, 4),
                    "future_price": round(actual_future_price, 4),
                    "model_prob": round(model_p_up * 100, 1),
                    "mkt_prob": round(mkt_p * 100, 1),
                    "edge": round(edge * 100, 1),
                    "result": "ربح (WIN)" if won else "خسارة (LOSS)",
                    "pnl": round(pnl, 2),
                    "bankroll": round(bankroll[mode], 2)
                })
                
    return pd.DataFrame(results["naive"]), pd.DataFrame(results["realistic"])

def summarize_trades(df_trades, initial_bankroll):
    if df_trades.empty:
        return {"count": 0, "win_rate": 0, "total_pnl": 0, "max_dd": 0, "final_bankroll": initial_bankroll}
    count = len(df_trades)
    wins = len(df_trades[df_trades["pnl"] > 0])
    win_rate = (wins / count) * 100
    total_pnl = df_trades["pnl"].sum()
    final_br = df_trades["bankroll"].iloc[-1]
    
    # حساب أقصى تراجع (Max Drawdown)
    cum_max = df_trades["bankroll"].cummax()
    dd = ((cum_max - df_trades["bankroll"]) / cum_max) * 100
    max_dd = dd.max() if not dd.empty else 0
    
    return {
        "count": count,
        "win_rate": round(win_rate, 1),
        "total_pnl": round(total_pnl, 2),
        "max_dd": round(max_dd, 1),
        "final_bankroll": round(final_br, 2)
    }

# ---------------------------------------------------------
# 4. واجهة المستخدم الرسومية (Streamlit UI)
# ---------------------------------------------------------
st.title("📊 Quant Laplace — مختبر الاحتمالات للأسواق العالمية")
st.warning("⚠️ **تنبيه بحثي (PAPER · SIM):** هذه أداة محاكاة وتحليل إحصائي فقط وليست نصيحة مالية. الأداء التاريخي لا يضمن النتائج المستقبلية، ولا يقوم التطبيق بتنفيذ أي صفقات حقيقية تلقائياً.")

# القائمة الجانبية للإعدادات
st.sidebar.header("🌍 اختيار السوق والأصل")
 market_type = st.sidebar.selectbox(
    "نوع السوق",
    ["Crypto (Bybit)", "الذهب والمعادن (Gold/Metals)", "الفوركس (Forex)", "المؤشرات والأسهم العالمية"]
)

default_symbols = {
    "Crypto (Bybit)": ("BTCUSDT", 0.30),
    "الذهب والمعادن (Gold/Metals)": ("GC=F", 0.15),
    "الفوركس (Forex)": ("EURUSD=X", 0.12),
    "المؤشرات والأسهم العالمية": ("^NDX", 0.25)
}

def_sym, def_target = default_symbols[market_type]

symbol_help = {
    "Crypto (Bybit)": "أمثلة: BTCUSDT, ETHUSDT, SOLUSDT, XAUTUSDT",
    "الذهب والمعادن (Gold/Metals)": "أمثلة: GC=F (عقود الذهب), SI=F (الفضة)",
    "الفوركس (Forex)": "أمثلة: EURUSD=X, GBPUSD=X, USDJPY=X",
    "المؤشرات والأسهم العالمية": "أمثلة: ^NDX (ناسداك), ^GSPC (S&P500), AAPL"
}
  "الذهب والمعادن (Gold/Metals)": "أمثلة: GC=F (عقود الذهب), SI=F (الفضة)",
    "الفوركس (Forex)": "أمثلة: EURUSD=X, GBPUSD=X, USDJPY=X",
    "المؤشرات والأسهم العالمية": "أمثلة: ^NDX (ناسداك), ^GSPC (S&P500), AAPL"
}

symbol = st.sidebar.text_input("رمز الأصل (Symbol)", value=def_sym, help=symbol_help[market_type])
interval = st.sidebar.selectbox("الإطار الزمني (Timeframe)", ["5m", "15m", "1h", "1d"], index=1)

st.sidebar.header("⚙️ إعدادات نموذج لابلاس")
target_pct = st.sidebar.number_input("نسبة الحركة المستهدفة (%)", min_value=0.01, max_value=10.0, value=def_target, step=0.05)
horizon = st.sidebar.slider("الأفق الزمني (عدد الشموع القادمة)", min_value=1, max_value=24, value=4)
window = st.sidebar.slider("نافذة البيانات التاريخية (Bars)", min_value=30, max_value=300, value=60)
edge_thresh = st.sidebar.slider("الحد الأدنى للأفضلية (Edge %)", min_value=1, max_value=30, value=8) / 100.0

st.sidebar.header("💰 إدارة رأس المال (للمحاكاة)")
initial_bankroll = st.sidebar.number_input("رأس المال الافتراضي ($)", value=1000.0, step=100.0)
stake_frac = st.sidebar.slider("حجم الصفقة من رأس المال (%)", 1, 20, 5) / 100.0
max_stake = st.sidebar.number_input("الحد الأقصى للصفقة ($)", value=100.0)
fee_pct = st.sidebar.number_input("العمولة / السبريد (%)", value=1.0, step=0.1)

# التبويبات الرئيسية
tab1, tab2 = st.tabs(["🧪 الاختبار الخلفي الشامل (Backtest)", "📡 المراقب الحي والتنبيهات (Live Alert)"])

with tab1:
    if st.button("🚀 تشغيل المحاكاة والاختبار الآن", type="primary"):
        with st.spinner(f"جاري جلب بيانات {symbol} وحساب احتمالات لابلاس..."):
            df, err = fetch_data(market_type, symbol, interval)
            
        if err:
            st.error(err)
        else:
            st.success(f"تم جلب {len(df)} شمعة تاريخية بنجاح لـ **{symbol}**.")
            df_naive, df_real = run_backtest(
                df, window, horizon, target_pct, edge_thresh, stake_frac, max_stake, fee_pct, initial_bankroll
            )
            
            sum_naive = summarize_trades(df_naive, initial_bankroll)
            sum_real = summarize_trades(df_real, initial_bankroll)
            
            st.subheader("⚖️ مقارنة الأداء: السوق الواقعي مقابل السيناريو المثالي")
            col1, col2 = st.columns(2)
            
            with col1:
                st.info("### 1️⃣ السيناريو الواقعي (Realistic Market)")
                st.caption("يفترض أن السوق يمتص 85% من الإشارة مسبقاً + ضوضاء وعمولات.")
                c1, c2, c3 = st.columns(3)
                c1.metric("عدد الصفقات", sum_real["count"])
                c2.metric("نسبة النجاح", f"{sum_real['win_rate']}%")
                c3.metric("الرصيد النهائي", f"${sum_real['final_bankroll']}", f"{sum_real['total_pnl']}$")
                st.write(f"**أقصى تراجع (Max Drawdown):** {sum_real['max_dd']}%")
                
            with col2:
                st.warning("### 2️⃣ السيناريو المثالي الساذج (Naive 0.50 Baseline)")
                st.caption("سيناريو خيالي يفترض أن السوق لا يعرف شيئاً ويسعّر كل الاحتمالات بـ 50%.")
                c1, c2, c3 = st.columns(3)
                c1.metric("عدد الصفقات", sum_naive["count"])
                c2.metric("نسبة النجاح", f"{sum_naive['win_rate']}%")
                c3.metric("الرصيد النهائي", f"${sum_naive['final_bankroll']}", f"{sum_naive['total_pnl']}$")
                st.write(f"**أقصى تراجع (Max Drawdown):** {sum_naive['max_dd']}%")
            
            # رسم منحنى رأس المال
            if not df_real.empty or not df_naive.empty:
                fig = go.Figure()
                if not df_real.empty:
                    fig.add_trace(go.Scatter(x=df_real["timestamp"], y=df_real["bankroll"], mode="lines", name="السوق الواقعي (Realistic)", line=dict(color="#00CC96", width=2.5)))
                if not df_naive.empty:
                    fig.add_trace(go.Scatter(x=df_naive["timestamp"], y=df_naive["bankroll"], mode="lines", name="السوق الساذج (Naive)", line=dict(color="#FFA15A", dash="dash")))
                fig.update_layout(title="منحنى نمو رأس المال المحاكى (PAPER · SIM)", xaxis_title="الوقت", yaxis_title="الرصيد ($)", template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("📋 سجل جميع الصفقات (السوق الواقعي - بدون انتقاء)")
                st.dataframe(df_real, use_container_width=True)
            else:
                st.info("لم تتجاوز أي فرصة حد الأفضلية (Edge) المطلوب في هذه الفترة. جرب تقليل نسبة الحركة المستهدفة أو حد الأفضلية.")

with tab2:
    st.subheader(f"📡 مراقبة السوق الحي: {symbol}")
    st.caption("هذا الوضع للقراءة والتنبيه فقط. يجب عليك التحقق من السعر الفعلي في منصتك قبل اتخاذ أي قرار.")
    
    live_edge_thresh = st.slider("حد التنبيه الحي (أعلى من الباك-تيست للأمان %)", 5, 40, 15) / 100.0
    
    if st.button("🔄 فحص السعر والاحتمالية الآن"):
        df_live, err = fetch_data(market_type, symbol, interval, limit=window + horizon + 10)
        if err:
            st.error(err)
        else:
            prices = df_live["price"].values
            log_returns = np.log(prices[horizon:] / prices[:-horizon])
            mu, b = fit_laplace(log_returns[-window:])
            
            spot = prices[-1]
            target_up = spot * (1 + target_pct / 100.0)
            prob_up = laplace_prob_up(spot, target_up, mu, b)
            edge = prob_up - 0.50
            
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("السعر الحالي (Spot)", f"{spot:,.4f}")
            m2.metric(f"الهدف (+{target_pct}%)", f"{target_up:,.4f}")
            m3.metric("احتمالية لابلاس للصعود", f"{prob_up*100:.1f}%")
            m4.metric("الأفضلية (Edge vs 50%)", f"{edge*100:.1f}%")
            
            if edge >= live_edge_thresh:
                st.success(f"🚨 **تنبيه فرصة (ALERT):** احتمالية الصعود ({prob_up*100:.1f}%) تتجاوز حد الأمان! (تحقق من السعر والسبريد في منصتك قبل التنفيذ اليدوي).")
            else:
                st.info("⏳ **لا يوجد تنبيه حالياً:** الاحتمالية ضمن النطاق الطبيعي للسوق.")
