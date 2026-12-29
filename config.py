from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

SECTORS = {
    "Financial Services": [
        "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "AXISBANK.NS",
        "KOTAKBANK.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "SHRIRAMFIN.NS",
        "BSE.NS", "SBILIFE.NS", "HDFCLIFE.NS", "JIOFIN.NS",
    ],
    "Information Technology": ["TCS.NS", "INFY.NS", "HCLTECH.NS", "TECHM.NS"],
    "Oil, Gas & Fuels": ["RELIANCE.NS", "ONGC.NS", "COALINDIA.NS"],
    "Automobile": ["M&M.NS", "MARUTI.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "TMPV.NS"],
    "Healthcare": ["SUNPHARMA.NS", "APOLLOHOSP.NS", "DRREDDY.NS", "CIPLA.NS", "MAXHEALTH.NS"],
    "FMCG": ["ITC.NS", "HINDUNILVR.NS", "NESTLEIND.NS", "TATACONSUM.NS"],
    "Metals & Mining": ["TATASTEEL.NS", "HINDALCO.NS", "JSWSTEEL.NS", "ADANIENT.NS"],
    "Consumer & Retail": ["TITAN.NS", "ASIANPAINT.NS", "ETERNAL.NS", "TRENT.NS"],
    "Power, Telecom & Defence": ["NTPC.NS", "POWERGRID.NS", "BHARTIARTL.NS", "BEL.NS"],
    "Infra, Cement & Services": ["LT.NS", "ULTRACEMCO.NS", "GRASIM.NS", "ADANIPORTS.NS", "INDIGO.NS"],
}

STOCKS = [sym for syms in SECTORS.values() for sym in syms]
SYMBOL_TO_SECTOR = {sym: sec for sec, syms in SECTORS.items() for sym in syms}

BASE_DIR = Path(__file__).resolve().parent.parent
PORTFOLIO_FILE = BASE_DIR / "portfolio_data.json"
ALERTS_FILE = BASE_DIR / "alerts_data.json"
NSE_COOKIE_DIR = Path.home() / ".nse_cookies"
DATA_CACHE_DIR = BASE_DIR / "market_data_cache"
DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PORTFOLIO = [
    {"Stock": "RELIANCE.NS", "Shares": 0, "Buy Price": 1350.00},
    {"Stock": "TCS.NS", "Shares": 0, "Buy Price": 2350.00},
]


def is_nse_market_open(now_ist: Optional[datetime] = None) -> bool:
    """Returns True during NSE regular trading hours (Mon-Fri, 09:15 to 15:30 IST)."""
    dt = now_ist or datetime.now(IST)
    if dt.weekday() >= 5:
        return False
    mins = dt.hour * 60 + dt.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 30)


def get_ist_market_status() -> tuple[str, str, str]:
    """Returns formatted IST date, time, and NSE regular trading session status."""
    now_ist = datetime.now(IST)
    date_str = now_ist.strftime("%a, %d %b %Y")
    time_str = now_ist.strftime("%I:%M:%S %p IST")
    status_label = (
        "NSE Market Open"
        if is_nse_market_open(now_ist)
        else "NSE Market Closed (Weekend / After Hours)"
    )
    return date_str, time_str, status_label