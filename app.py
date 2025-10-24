# === AUTO MULTIBAGGER ANALYSER (WEB + TECHNICAL + FUNDAMENTALS) ===
# Copy, paste, and run: python3 app.py

from flask import Flask, render_template_string, request, jsonify, Response, send_file
import yfinance as yf
import pandas as pd
import numpy as np
import time, random
import io
from concurrent.futures import ThreadPoolExecutor

app = Flask(__name__)

# ========= HTML TEMPLATE =========
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Auto Multibagger Analyser</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f7f8fa; color: #222; padding: 20px; }
        h1 { text-align: center; color: #2c3e50; }
        table { border-collapse: collapse; width: 100%; margin-top: 20px; }
        th, td { border: 1px solid #ccc; padding: 8px; text-align: center; }
        th { background: #34495e; color: #fff; }
        tr:nth-child(even) { background: #ecf0f1; }
        .loading { text-align:center; font-size:18px; color:#888; }
        button { display: block; margin: 20px auto; padding: 10px 20px; font-size: 16px; background: #2c3e50; color: #fff; border: none; cursor: pointer; }
        button:hover { background: #34495e; }
        .download { margin-top: 20px; text-align: center; }
    </style>
    <script>
        function startAnalysis() {
            const eventSource = new EventSource('/progress');
            eventSource.onmessage = function(event) {
                const data = JSON.parse(event.data);
                if (data.done) {
                    document.body.innerHTML = data.table_html + '<div class="download"><a href="/download" download><button>Download Top 20 Stocks</button></a></div>';
                    eventSource.close();
                } else {
                    document.getElementById('loading').innerText = `⏳ Fetched ${data.fetched} stocks...`;
                }
            };
        }
    </script>
</head>
<body>
    <h1>📊 Auto Multibagger Analyser</h1>
    <p style="text-align:center;">Analysing fundamentals + technicals of top NSE stocks (free, no API)</p>
    <button onclick="startAnalysis()">Start Analysis</button>
    <p id="loading" class="loading">⏳ Waiting to start analysis...</p>
</body>
</html>
"""

# ========= FUNCTIONS =========

def get_stock_data(symbol):
    try:
        ticker = yf.Ticker(symbol + ".NS")
        info = ticker.info
        hist = ticker.history(period="6mo", interval="1d")
        if hist.empty:
            return None
        price = info.get("currentPrice") or hist["Close"][-1]

        # --- Technicals ---
        hist["MA50"] = hist["Close"].rolling(50).mean()
        hist["MA200"] = hist["Close"].rolling(200).mean()
        delta = hist["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss
        hist["RSI"] = 100 - (100 / (1 + rs))
        exp1 = hist["Close"].ewm(span=12, adjust=False).mean()
        exp2 = hist["Close"].ewm(span=26, adjust=False).mean()
        hist["MACD"] = exp1 - exp2
        hist["Signal"] = hist["MACD"].ewm(span=9, adjust=False).mean()

        return {
            "symbol": symbol,
            "name": info.get("longName", symbol),
            "sector": info.get("sector", "N/A"),
            "price": price,
            "pe": info.get("trailingPE", np.nan),
            "pb": info.get("priceToBook", np.nan),
            "roe": (info.get("returnOnEquity") or 0) * 100,
            "de": info.get("debtToEquity", np.nan),
            "epsGrowth5Y": (info.get("earningsGrowth") or 0) * 100,
            "salesGrowth5Y": (info.get("revenueGrowth") or 0) * 100,
            "rsi": round(hist["RSI"].iloc[-1], 2),
            "macd": round(hist["MACD"].iloc[-1], 2),
            "signal": round(hist["Signal"].iloc[-1], 2),
            "ma50": round(hist["MA50"].iloc[-1], 2),
            "ma200": round(hist["MA200"].iloc[-1], 2),
        }
    except Exception as e:
        print(f"Error fetching data for {symbol}: {e}")
        return None


def normalize(series):
    if series.max() - series.min() == 0:
        return series * 0
    return (series - series.min()) / (series.max() - series.min())


def compute_score(df):
    df["Norm_Growth"] = (normalize(df["epsGrowth5Y"]) + normalize(df["salesGrowth5Y"])) / 2
    df["Norm_Profit"] = normalize(df["roe"])
    df["Norm_Leverage"] = (1 - normalize(df["de"])).clip(lower=0)
    df["Norm_Valuation"] = ((1 - normalize(df["pe"])) + (1 - normalize(df["pb"]))) / 2
    df["MA_Signal"] = np.where(df["ma50"] > df["ma200"], 1, 0)
    df["MACD_Signal"] = np.where(df["macd"] > df["signal"], 1, 0)
    df["RSI_Signal"] = np.where((df["rsi"] > 40) & (df["rsi"] < 70), 1, 0)
    df["Tech_Score"] = (df["MA_Signal"] + df["MACD_Signal"] + df["RSI_Signal"]) / 3
    df["Score"] = (df["Norm_Growth"]*0.3 +
                   df["Norm_Profit"]*0.2 +
                   df["Norm_Valuation"]*0.2 +
                   df["Norm_Leverage"]*0.1 +
                   df["Tech_Score"]*0.2)
    return df


def build_table(df):
    table_html = "<table><tr><th>Stock</th><th>Sector</th><th>PE</th><th>PB</th><th>ROE%</th><th>D/E</th><th>EPS5Y%</th><th>Sales5Y%</th><th>RSI</th><th>MACD</th><th>Score</th></tr>"
    for _, r in df.iterrows():
        table_html += f"<tr><td>{r['symbol']}</td><td>{r['sector']}</td><td>{round(r['pe'],1)}</td><td>{round(r['pb'],1)}</td><td>{round(r['roe'],1)}</td><td>{round(r['de'],2)}</td><td>{round(r['epsGrowth5Y'],1)}</td><td>{round(r['salesGrowth5Y'],1)}</td><td>{r['rsi']}</td><td>{r['macd']}</td><td><b>{round(r['Score'],2)}</b></td></tr>"
    table_html += "</table>"
    return table_html

# ========= MAIN ROUTE =========
@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

@app.route("/progress")
def progress():
    def generate():
        nse_url = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
        df_all = pd.read_csv(nse_url)
        all_stocks = df_all['SYMBOL'].dropna().unique().tolist()
        random.shuffle(all_stocks)
        results = []

        def fetch_stock(symbol):
            data = get_stock_data(symbol)
            if data:
                results.append(data)
            return symbol

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(fetch_stock, sym): sym for sym in all_stocks}
            for i, future in enumerate(futures):
                future.result()  # Wait for the thread to complete
                yield f"data: {{\"fetched\": {i + 1}, \"done\": false}}\n\n"

        df = pd.DataFrame(results)
        for col in ["pe","pb","roe","de","epsGrowth5Y","salesGrowth5Y"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["pe","pb","roe","epsGrowth5Y","salesGrowth5Y"])
        df = compute_score(df)
        df = df.sort_values(by="Score", ascending=False)
        top20 = df.head(20)
        table_html = build_table(top20)
        yield f"data: {{\"done\": true, \"table_html\": \"{table_html.replace('\\', '\\\\').replace('"', '\\\"')}\"}}\n\n"

    return Response(generate(), content_type='text/event-stream')

@app.route("/download")
def download():
    nse_url = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
    df_all = pd.read_csv(nse_url)
    all_stocks = df_all['SYMBOL'].dropna().unique().tolist()
    random.shuffle(all_stocks)
    results = []

    for sym in all_stocks[:100]:  # limit for speed
        data = get_stock_data(sym)
        if data:
            results.append(data)

    df = pd.DataFrame(results)
    for col in ["pe","pb","roe","de","epsGrowth5Y","salesGrowth5Y"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["pe","pb","roe","epsGrowth5Y","salesGrowth5Y"])
    df = compute_score(df)
    df = df.sort_values(by="Score", ascending=False)
    top20 = df.head(20)

    # Create CSV in memory
    csv_buffer = io.StringIO()
    top20.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)

    return send_file(io.BytesIO(csv_buffer.getvalue().encode()),
                     mimetype='text/csv',
                     as_attachment=True,
                     download_name='top_20_stocks.csv')

# ========= RUN APP =========
if __name__ == "__main__":
    app.run(debug=True, port=5004)
