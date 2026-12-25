"""Speed of the browser network: evaluations per second in headless Chromium, one thread."""
import functools, http.server, os, pathlib, threading
from playwright.sync_api import sync_playwright
DEMO = pathlib.Path(__file__).resolve().parent.parent / "demo"
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DEMO)))
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    pg = b.new_page()
    pg.goto(f"http://127.0.0.1:{srv.server_port}/")
    pg.add_script_tag(url="c4.js")
    print(pg.evaluate("""async () => {
      const m = (await (await fetch('models/models.json')).json()).at(-1);
      const net = new C4.Net(await (await fetch(m.file)).arrayBuffer(), m.ch, m.blocks);
      const out = {};
      const run = (name, n, f) => { for (let i = 0; i < 40; i++) f(); const t = performance.now();
        for (let i = 0; i < n; i++) f(); out[name] = +((performance.now() - t) / n).toFixed(3); };
      const bd = C4.Board.from([3, 3, 2, 4]);
      run('ms per evaluation', 200, () => net.run(bd));
      const t = performance.now(), s = new C4.Search(net); s.start(bd);
      while (s.done < 200) s.step();
      out['ms per 200-simulation move'] = Math.round(performance.now() - t); out.evals = s.evals;
      return out; }"""))
    b.close()
