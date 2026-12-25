"""Screenshots of the demo mid-game: python scripts/screenshot.py OUTDIR"""
import functools, http.server, os, pathlib, sys, threading
from playwright.sync_api import expect, sync_playwright
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
DEMO = pathlib.Path(__file__).resolve().parent.parent / "demo"
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(DEMO)))
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    for name, w, h, scheme in (("desktop", 1100, 860, "light"), ("phone", 375, 760, "light"), ("phone-dark", 375, 760, "dark")):
        pg = b.new_page(viewport={"width": w, "height": h}, color_scheme=scheme, device_scale_factor=1.5)
        pg.goto(f"http://127.0.0.1:{srv.server_port}/")
        for i, c in enumerate((3, 3, 2, 4)):
            expect(pg.locator("#status")).to_have_text("Your turn.", timeout=20000)
            pg.locator(".col").nth(c).click()
            expect(pg.locator(".cell.agent")).to_have_count(i + 1, timeout=20000)
        pg.wait_for_timeout(500)
        pg.screenshot(path=out / f"{name}.png", full_page=True)
    b.close()
