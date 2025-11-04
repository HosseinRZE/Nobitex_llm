# --- config/tools.py ---
from langchain_core.tools import tool

@tool
def place_binance_order(symbol: str, quantity: float, side: str):
    """Places a market order on Binance. Use this to buy or sell a cryptocurrency.
    ... [rest of your docstring] ...
    """
    print(f"\n--- API CALL: {side} {quantity} of {symbol} ---")
    return f"Order executed successfully: {side} {quantity} of {symbol}. Fake ID: FAKE_ORDER_123"

TOOLS = [place_binance_order]