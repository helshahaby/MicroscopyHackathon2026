"""Real-browser check of dashboard pages via the Chrome DevTools Protocol (no extra packages: uses `websockets`,
which ships with Streamlit).  For each page: navigate, wait until all Plotly charts are rendered in the DOM and
Streamlit is idle, report time-to-render, a main-thread responsiveness probe, and save a screenshot.

Usage:  python scripts/browser_check.py http://localhost:8597 explorer demo1 ...
"""
import asyncio
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUT = Path(__file__).resolve().parents[1] / "outputs" / "logs" / "browser"


class CDP:
    def __init__(self, ws):
        self.ws, self.i = ws, 0

    async def call(self, method, **params):
        self.i += 1
        mid = self.i
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == mid:
                return msg.get("result", msg)

    async def js(self, expr):
        r = await self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        return r.get("result", {}).get("value")


async def check(base, pages, timeout=90):
    OUT.mkdir(parents=True, exist_ok=True)
    profile = OUT / f"profile_{int(time.time())}"
    proc = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--remote-debugging-port=9333",
                             "--window-size=1600,2000", "--user-data-dir=" + str(profile), "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ws_url = None
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json"))
                ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t.get("type") == "page")
                break
            except Exception:
                await asyncio.sleep(0.2)
        if ws_url is None:
            raise RuntimeError("Chrome DevTools endpoint did not start (port 9333 busy or Chrome failed to launch)")
        cdp = CDP(await websockets.connect(ws_url, max_size=200 * 1024 * 1024))
        await cdp.call("Page.enable")
        await cdp.call("Runtime.enable")
        results = []
        for page in pages:
            t0 = time.time()
            await cdp.call("Page.navigate", url=f"{base}/{page}")
            status, n_plots, stalls = "timeout", 0, []
            while time.time() - t0 < timeout:
                await asyncio.sleep(0.5)
                # responsiveness probe: how long does a trivial evaluation take? (>2 s ⇒ main thread blocked)
                p0 = time.time()
                info = await cdp.js("""(() => {
                    const running = !!document.querySelector('[data-testid="stStatusWidget"]');
                    const plots = document.querySelectorAll('.js-plotly-plot').length;
                    const exc = document.querySelectorAll('[data-testid="stException"]').length;
                    const app = !!document.querySelector('[data-testid="stAppViewContainer"]');
                    return {running, plots, exc, app};
                })()""")
                stalls.append(time.time() - p0)
                if info and info["app"] and not info["running"] and info["plots"] > 0 and time.time() - t0 > 3:
                    await asyncio.sleep(1.5)       # let plotly finish layout
                    info2 = await cdp.js("document.querySelectorAll('.js-plotly-plot .main-svg').length")
                    status, n_plots = ("exception" if info["exc"] else "rendered"), info["plots"]
                    break
                if info and info["app"] and not info["running"] and page in ("overview", "reports", "validation", "cross") \
                        and time.time() - t0 > 4:
                    status, n_plots = ("exception" if info["exc"] else "rendered"), info["plots"]
                    break
            shot = await cdp.call("Page.captureScreenshot", format="png")
            (OUT / f"{page}.png").write_bytes(base64.b64decode(shot["data"]))
            results.append({"page": page, "status": status, "seconds": round(time.time() - t0, 1), "plots": n_plots,
                            "max_main_thread_probe_s": round(max(stalls) if stalls else 0, 2)})
            print(results[-1], flush=True)
        return results
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        import shutil
        shutil.rmtree(profile, ignore_errors=True)   # Chrome profiles are ~50 MB each; never leave them behind


if __name__ == "__main__":
    base = sys.argv[1]
    res = asyncio.run(check(base, sys.argv[2:] or ["explorer"]))
    sys.exit(0 if all(r["status"] == "rendered" for r in res) else 1)
