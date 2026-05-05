from fastmcp import FastMCP
import datetime

# ─────────────────────────────────────────
# CREATE MCP SERVER
# ─────────────────────────────────────────
mcp = FastMCP("My AI Tools Server")

# ─────────────────────────────────────────
# TOOL 1: CALCULATOR
# ─────────────────────────────────────────
@mcp.tool()
def calculator(expression: str) -> str:
    """Calculate any math expression like 2+2 or 100*50"""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except:
        return "Error: Invalid math expression"

# ─────────────────────────────────────────
# TOOL 2: WEATHER
# ─────────────────────────────────────────
@mcp.tool()
def get_weather(city: str) -> str:
    """Get current weather for a city"""
    weather_data = {
        "lahore": "35°C, Sunny",
        "karachi": "32°C, Humid",
        "islamabad": "28°C, Cloudy",
        "peshawar": "30°C, Windy",
        "sahiwal": "36°C, Sunny"
    }
    city_lower = city.lower()
    if city_lower in weather_data:
        return f"Weather in {city}: {weather_data[city_lower]}"
    return f"Weather data not available for {city}"

# ─────────────────────────────────────────
# TOOL 3: DATE AND TIME
# ─────────────────────────────────────────
@mcp.tool()
def get_datetime() -> str:
    """Get current date and time"""
    now = datetime.datetime.now()
    return f"Current date and time: {now.strftime('%Y-%m-%d %H:%M:%S')}"

# ─────────────────────────────────────────
# TOOL 4: WORD COUNTER
# ─────────────────────────────────────────
@mcp.tool()
def word_counter(text: str) -> str:
    """Count the number of words in a text"""
    count = len(text.split())
    return f"Word count: {count} words"

# ─────────────────────────────────────────
# RUN THE SERVER
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 MCP Server starting...")
    print("📡 Server running with 4 tools:")
    print("   1. calculator")
    print("   2. get_weather")
    print("   3. get_datetime")
    print("   4. word_counter")
    mcp.run(transport="sse", host="127.0.0.1", port=8000)