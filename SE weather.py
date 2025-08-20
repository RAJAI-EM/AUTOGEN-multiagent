# autogen_chennai_events.py
import os
from dotenv import load_dotenv
import tkinter as tk
from tkinter import ttk, scrolledtext
import threading
import asyncio
import requests
from datetime import datetime
from typing import List

# Autogen & OpenAI
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
import openai

# ---------------- load keys ----------------
load_dotenv()
WEATHERAPI_KEY = os.getenv("WEATHERAPI_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
openai.api_key = OPENAI_API_KEY

# --------------- event definitions (ordered) ---------------
# each entry: display name -> date string(s) & lat/lon & location text
EVENTS = {
    "AI offline - 30-31 Aug 2025": {
        "dates": ["2025-08-30", "2025-08-31"],
        "location": "IITM Research Park, Chennai",
        "latlon": ("12.9911", "80.2337"),
        "desc": "benefit of learning AI"
    },
    "RUN with Dharani - 21 Sep 2025": {
        "dates": ["2025-09-21"],
        "location": "Sathyabama University, Chennai",
        "latlon": ("12.8722", "80.2220"),
        "desc": "benefits of running"
    },
    "Reclaim your life - 11 Oct 2025": {
        "dates": ["2025-10-11"],
        "location": "Kotturpuram, Chennai",
        "latlon": ("13.0168", "80.2416"),
        "desc": "benefits of reclaiming your life"
    }
}
ORDERED_KEYS = list(EVENTS.keys())

# ---------------- WeatherAPI tool (async wrapper) ----------------
WEATHERAPI_URL = "https://api.weatherapi.com/v1/future.json"

async def weather_tool(lat: str, lon: str, date_iso: str) -> str:
    """Call WeatherAPI by lat,lon for a given date_iso (YYYY-MM-DD)."""
    try:
        if not WEATHERAPI_KEY:
            # simulated fallback for demo/no key
            return f"{date_iso} - Simulated Sunny. Temps: 25°C - 33°C. Precipitation: 0 mm. Chance of rain: 5%."
        q = f"{lat},{lon}"
        params = {"key": WEATHERAPI_KEY, "q": q, "dt": date_iso}
        resp = requests.get(WEATHERAPI_URL, params=params, timeout=12)
        data = resp.json()
        if resp.status_code != 200 or "error" in data:
            msg = data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else data.get("error")
            return f"No forecast for {date_iso}. ({msg})"
        forecast = data.get("forecast", {}).get("forecastday", [])
        if not forecast:
            return f"No forecast data for {date_iso}."
        day = forecast[0]["day"]
        condition = day.get("condition", {}).get("text", "N/A")
        min_t = day.get("mintemp_c", "N/A")
        max_t = day.get("maxtemp_c", "N/A")
        prec = day.get("totalprecip_mm", "N/A")
        chance = day.get("daily_chance_of_rain", "N/A")
        umbrella = ""
        try:
            c = int(chance) if isinstance(chance, (int, float, str)) else None
            if c is not None and c >= 50:
                umbrella = " 🌂 Bring an umbrella."
        except Exception:
            umbrella = ""
        return f"{date_iso} - {condition}. Temps: {min_t}°C - {max_t}°C. Precipitation: {prec} mm. Chance of rain: {chance}%." + umbrella
    except Exception as e:
        return f"WeatherAPI error: {e}"

# ---------------- Autogen agent setup ----------------
# Use OpenAIChatCompletionClient as the model client for autogen agents.
model_client = OpenAIChatCompletionClient(model="gpt-3.5-turbo", api_key=OPENAI_API_KEY)

# Weather agent exposes weather_tool as a tool (Autogen will call it)
weather_agent = AssistantAgent(
    name="weather_agent",
    model_client=model_client,
    tools=[weather_tool],
    system_message="You are a weather assistant. When asked, call the weather_tool with lat, lon and date and return the tool's text only."
)

# Motivation agent uses the model to produce a short 1-2 sentence message
motivation_agent = AssistantAgent(
    name="motivation_agent",
    model_client=model_client,
    tools=[],
    system_message="You are a concise motivational coach. Produce one short 1-2 sentence motivational message tailored to the event context."
)

# ---------------- Helpers: robust streaming with timeout ----------------
def run_agent_stream_with_timeout(agent: AssistantAgent, task: str, timeout: float = 12.0) -> str:
    """
    Run agent.run_stream(task=...) and try to collect useful messages.
    Uses asyncio.wait_for to bound the wait time. Returns aggregated text or empty string.
    """
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stream = agent.run_stream(task=task)
        collected = []

        async def consume():
            async for m in stream:
                # m.content may be list (tool call) or string
                content = getattr(m, "content", None)
                if content:
                    # If content is a list (tool call objects), extract inner 'content' if present
                    if isinstance(content, list):
                        for item in content:
                            # item may be FunctionCall, FunctionExecutionResult, etc. Try to fetch .content
                            inner = getattr(item, "content", None)
                            if inner:
                                collected.append(str(inner))
                            else:
                                collected.append(str(item))
                    else:
                        collected.append(str(content))
        # bound the consume coroutine by timeout
        loop.run_until_complete(asyncio.wait_for(consume(), timeout=timeout))
        # filter out verbose functioncall strings and tool metadata if present
        filtered = []
        for c in collected:
            s = str(c).strip()
            # skip obvious internal noise
            if s.lower().startswith("functioncall(") or s.lower().startswith("toolcallexecution") or s.lower().startswith("toolcallrequestevent"):
                continue
            filtered.append(s)
        return "\n".join(filtered).strip()
    except asyncio.TimeoutError:
        return ""  # timeout -> empty so caller can fallback
    except Exception:
        return ""

# ---------------- Motivation prompt ----------------
def build_motivation_prompt(event_name: str, desc: str) -> str:
    if "run" in event_name.lower():
        topic = "running and fitness"
    elif "ai" in event_name.lower():
        topic = "artificial intelligence and learning"
    elif "reclaim" in event_name.lower():
        topic = "personal growth and reclaiming life"
    else:
        topic = desc or "your event"
    return f"Write a short, 1-2 sentence motivational message tailored to {topic}. Event: '{event_name}'."

# ---------------- Main orchestration for a selected event ----------------
def fetch_event_info(event_key: str, ui_append) -> None:
    """
    Fetch weather (for 1 or 2 dates) and motivation for event_key.
    ui_append is a callable that appends text safely to GUI (string).
    """
    try:
        data = EVENTS[event_key]
        dates = data["dates"]  # list of ISO strings
        lat, lon = data["latlon"]
        location_text = data["location"]
        desc = data.get("desc", "")

        ui_append(f"\nEvent: {event_key}\nLocation: {location_text}\nDates: {', '.join(dates)}\n\n")

        # 1) Weather for each date via autogen weather_agent (task instructing the agent to call the tool)
        weather_blocks = []
        for d in dates:
            ui_append(f"[Weather] Fetching for {d} ...\n")
            # Task: strongly instruct the agent to call weather_tool with lat, lon, date
            task = (
                f'Call weather_tool with arguments {{ "lat": "{lat}", "lon": "{lon}", "date_iso": "{d}" }} '
                f'and return only the tool response text.'
            )
            weather_text = run_agent_stream_with_timeout(weather_agent, task, timeout=10.0)
            if not weather_text:
                # fallback: direct call to the tool (synchronous)
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    weather_text = loop.run_until_complete(weather_tool(lat, lon, d))
                except Exception as e:
                    weather_text = f"(Weather fetch failed: {e})"
            weather_blocks.append(weather_text)
            ui_append(f"[Weather] {d}: {weather_text}\n")

        # 2) Motivation via autogen motivation_agent
        ui_append("[Motivation] Generating motivational message...\n")
        prompt = build_motivation_prompt(event_key, desc)
        # Use a task that is clearly a final user instruction
        mot_task = f"{prompt}"
        mot_text = run_agent_stream_with_timeout(motivation_agent, mot_task, timeout=8.0)
        if not mot_text:
            # fallback template
            if "run" in event_key.lower():
                mot_text = "Run with heart — prepare, pace yourself, and enjoy every step."
            elif "ai" in event_key.lower():
                mot_text = "Bring curiosity and a beginner's mind — every question opens a new path."
            elif "reclaim" in event_key.lower():
                mot_text = "Start small, stay steady — reclaiming your life is a step-by-step journey."
            else:
                mot_text = "Show up, give your best, and learn from the rest."

        # final composition
        ui_append("\n--- FINAL OUTPUT ---\n")
        # show weather lines, coloring decisions are handled by GUI append function
        for w in weather_blocks:
            ui_append(w + "\n", is_weather=True)
        ui_append("\nMotivational Message:\n", is_header=True)
        ui_append(mot_text + "\n", is_motivation=True)
    except Exception as e:
        ui_append(f"Error: {e}\n")

# ---------------- GUI (Tkinter) ----------------
def main_gui():
    root = tk.Tk()
    root.title("RAJ Autogen — SE Chennai Event Weather & Motivation")
    root.geometry("820x560")

    top = ttk.Frame(root)
    top.pack(fill=tk.X, padx=10, pady=8)

    ttk.Label(top, text="Select Event:", font=("Arial", 11)).pack(side=tk.LEFT)
    cmb = ttk.Combobox(top, values=ORDERED_KEYS, width=55, state="readonly")
    cmb.pack(side=tk.LEFT, padx=8)
    if ORDERED_KEYS:
        cmb.current(0)

    btn = ttk.Button(top, text="Get Info")
    btn.pack(side=tk.LEFT, padx=6)

    output = scrolledtext.ScrolledText(root, wrap=tk.WORD, font=("Consolas", 11))
    output.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    # configure tags for coloring
    output.tag_configure("rain", foreground="blue")
    output.tag_configure("motivation", foreground="green")
    output.tag_configure("header", foreground="purple", font=("Consolas", 12, "bold"))

    def gui_append(text: str, is_weather=False, is_motivation=False, is_header=False):
        """
        Thread-safe append to the output widget.
        - is_weather: lines mentioning rain will be colored blue
        - is_motivation: text colored green
        - is_header: purple bold
        """
        def _insert():
            if is_header:
                output.insert(tk.END, text, ("header",))
            elif is_motivation:
                output.insert(tk.END, text, ("motivation",))
            elif is_weather:
                # highlight lines that mention rain/shower/drizzle/storm
                lowered = text.lower()
                if any(k in lowered for k in ("rain", "shower", "drizzle", "storm", "precip")):
                    output.insert(tk.END, text, ("rain",))
                else:
                    output.insert(tk.END, text)
            else:
                output.insert(tk.END, text)
            output.see(tk.END)
        output.after(0, _insert)

    def on_get_info():
        selected = cmb.get()
        if not selected:
            gui_append("Please select an event.\n")
            return
        output.delete(1.0, tk.END)
        gui_append(f"Selected: {selected}\n\n")
        gui_append("Starting fetch (Autogen agents + WeatherAPI). This may take up to ~20s.\n\n")

        def worker():
            fetch_event_info(selected, gui_append)

        threading.Thread(target=worker, daemon=True).start()

    btn.configure(command=on_get_info)

    root.mainloop()

if __name__ == "__main__":
    main_gui()
