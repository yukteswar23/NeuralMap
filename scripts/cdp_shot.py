"""Minimal CDP driver for headless Edge: python scripts/cdp_shot.py <steps.json>. Steps: ["goto", url], ["wait", s],
["eval", js], ["key", k], ["click", x, y], ["drag", x0, y0, x1, y1], ["size", w, h, dpr], ["shot", path].
Prints eval results and console errors / exceptions (count at the end)."""
import asyncio, base64, json, subprocess, sys, time, urllib.request, os, tempfile, itertools

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


async def main(steps, port=9444):
    prof = tempfile.mkdtemp(prefix="edgeprof")
    proc = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}",
                             "--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist", "--window-size=1600,1000",
                             "--no-first-run", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import websockets
    for _ in range(60):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
            page = [t for t in tabs if t["type"] == "page"][0]
            break
        except Exception:
            time.sleep(0.25)
    ids = itertools.count(1)
    errors = []
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=2**28) as ws:
        pending = {}

        async def reader():
            async for msg in ws:
                m = json.loads(msg)
                if "id" in m and m["id"] in pending:
                    pending.pop(m["id"]).set_result(m)
                elif m.get("method") == "Runtime.consoleAPICalled":
                    p = m["params"]
                    txt = " ".join(str(a.get("value", a.get("description", ""))) for a in p["args"])
                    if p["type"] in ("error", "warning", "assert"):
                        errors.append(f"console.{p['type']}: {txt}")
                elif m.get("method") == "Runtime.exceptionThrown":
                    d = m["params"]["exceptionDetails"]
                    errors.append("exception: " + d.get("exception", {}).get("description", d.get("text"))
                                  + f" @ {d.get('url', '')}:{d.get('lineNumber', '')}:{d.get('columnNumber', '')}")
                elif m.get("method") == "Log.entryAdded":
                    e = m["params"]["entry"]
                    if e["level"] in ("error",):
                        errors.append(f"log.{e['level']}: {e['text']} {e.get('url','')}")

        rt = asyncio.create_task(reader())

        async def call(method, **params):
            i = next(ids)
            fut = asyncio.get_event_loop().create_future()
            pending[i] = fut
            await ws.send(json.dumps({"id": i, "method": method, "params": params}))
            r = await asyncio.wait_for(fut, 60)
            if "error" in r:
                raise RuntimeError(r["error"])
            return r["result"]

        await call("Runtime.enable"); await call("Log.enable"); await call("Page.enable")
        await call("Emulation.setDeviceMetricsOverride", width=1600, height=1000, deviceScaleFactor=1, mobile=False)
        for st in steps:
            kind = st[0]
            if kind == "goto":
                await call("Page.navigate", url=st[1])
            elif kind == "wait":
                await asyncio.sleep(st[1])
            elif kind == "eval":
                r = await call("Runtime.evaluate", expression=st[1], awaitPromise=True, returnByValue=True)
                if "exceptionDetails" in r:
                    print("EVAL-EXC", r["exceptionDetails"].get("exception", {}).get("description"))
                else:
                    print("EVAL", json.dumps(r["result"].get("value"))[:4000])
            elif kind == "key":
                key = st[1]
                codes = {" ": ("Space", 32), "ArrowLeft": ("ArrowLeft", 37), "ArrowRight": ("ArrowRight", 39),
                         "Escape": ("Escape", 27), "l": ("KeyL", 76), "Home": ("Home", 36), "End": ("End", 35),
                         "Tab": ("Tab", 9), "t": ("KeyT", 84), "PageUp": ("PageUp", 33), "PageDown": ("PageDown", 34)}
                code, vk = codes[key]
                text = key if len(key) == 1 else ""
                await call("Input.dispatchKeyEvent", type="keyDown", key=key, code=code, windowsVirtualKeyCode=vk, text=text)
                await call("Input.dispatchKeyEvent", type="keyUp", key=key, code=code, windowsVirtualKeyCode=vk)
            elif kind == "click":
                x, y = st[1], st[2]
                await call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
                await call("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1)
                await call("Input.dispatchMouseEvent", type="mouseReleased", x=x, y=y, button="left", clickCount=1)
            elif kind == "drag":
                x0, y0, x1, y1 = st[1:5]
                await call("Input.dispatchMouseEvent", type="mousePressed", x=x0, y=y0, button="left", clickCount=1)
                for i in range(1, 11):
                    await call("Input.dispatchMouseEvent", type="mouseMoved", x=x0 + (x1 - x0) * i / 10, y=y0 + (y1 - y0) * i / 10, button="left", buttons=1)
                    await asyncio.sleep(0.03)
                await call("Input.dispatchMouseEvent", type="mouseReleased", x=x1, y=y1, button="left", clickCount=1)
            elif kind == "size":
                await call("Emulation.setDeviceMetricsOverride", width=st[1], height=st[2], deviceScaleFactor=st[3] if len(st) > 3 else 1, mobile=False)
            elif kind == "shot":
                r = await call("Page.captureScreenshot", format="png")
                open(st[1], "wb").write(base64.b64decode(r["data"]))
                print("SHOT", st[1])
        rt.cancel()
    proc.terminate()
    print("ERRORS:", len(errors))
    for e in errors:
        print("  ", e)


if __name__ == "__main__":
    asyncio.run(main(json.load(open(sys.argv[1]))))
