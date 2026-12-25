"""Browser tests: JS against Python on fixed positions, and the page itself."""
import functools
import http.server
import json
import os
import pathlib
import random
import re
import threading

import numpy as np
import pytest
from playwright.sync_api import expect, sync_playwright

from tests.reference import Board

DEMO = pathlib.Path("demo")
if not (DEMO / "models" / "models.json").exists():
    pytest.skip("demo models not exported", allow_module_level=True)
MODELS = json.loads((DEMO / "models" / "models.json").read_text())


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture(scope="session")
def url():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(DEMO)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/"
    srv.shutdown()


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as p:
        # CHROMIUM: path of an installed browser, if not the one Playwright downloads
        b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        yield b
        b.close()


@pytest.fixture
def page(browser, url):
    pg = browser.new_page(viewport={"width": 1100, "height": 900})
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.on("console", lambda m: pg.errors.append(m.text) if m.type == "error" else None)
    pg.goto(url)
    expect(pg.locator("#status")).to_have_text("Your turn.")
    yield pg
    assert pg.errors == []
    pg.close()


def test_js_rules_match_reference(page):
    rng = random.Random(5)
    games, want = [], []
    for _ in range(300):
        b, seq = Board(), []
        while b.legal() and not b.winner():
            seq.append(rng.choice(b.legal()))
            b.play(seq[-1])
        games.append(seq)
        want.append([len(seq), b.winner() != 0, [x for row in b.g for x in row]])
    page.add_script_tag(url="c4.js")
    got = page.evaluate("""gs => gs.map(g => { const b = new C4.Board(); let early = false;
        g.forEach((c, i) => { early = early || b.over; b.play(c); });
        return early ? null : [b.n, b.won, Array.from(b.g)]; })""", games)
    assert got == want


@pytest.mark.parametrize("simd", [True, False], ids=["simd", "plain"])
@pytest.mark.parametrize("model", MODELS, ids=lambda m: m["label"])
def test_js_network_and_search_match_python(page, model, simd):
    ref = json.loads(pathlib.Path("tests/js_reference.json").read_text())[pathlib.Path(model["file"]).name]
    page.add_script_tag(url="c4.js")
    out = page.evaluate("""async ([m, refs, simd]) => {
        const net = new C4.Net(await (await fetch(m.file)).arrayBuffer(), m.ch, m.blocks, simd);
        if (net.simd !== simd) throw new Error("wrong kernel");
        return refs.map(r => {
            const b = C4.Board.from([...r.moves].map(c => c - 1)), o = net.run(b);
            const s = new C4.Search(net); s.start(b);
            while (s.done < r.sims) s.step();
            return {p: Array.from(o.p), v: o.v, ...s.result()};
        }); }""", [model, ref if simd else ref[:10], simd])
    dp = max(np.abs(np.subtract(o["p"], r["p"])).max() for o, r in zip(out, ref))
    dv = max(abs(o["v"] - r["v"]) for o, r in zip(out, ref))
    # share of simulations that went to a different root move
    moved = [np.abs(np.subtract(o["visits"], r["visits"])).sum() / 2 / r["sims"] for o, r in zip(out, ref)]
    same = np.mean([np.argmax(o["visits"]) == np.argmax(r["visits"]) for o, r in zip(out, ref)])
    print(f"\n{model['label']}: max |dp| {dp:.5f}, max |dv| {dv:.5f}, "
          f"visits moved mean {np.mean(moved):.4f} max {max(moved):.4f}, same move {same:.3f}")
    assert dp < 0.01 and dv < 0.01      # weights are rounded to 16 bits for the browser
    assert np.mean(moved) < 0.02 and same >= 0.95


def play_out(page, first):
    """Click random open columns until the game ends."""
    rng = random.Random(first)
    for _ in range(30):
        expect(page.locator("#status")).not_to_have_text("The agent is thinking…", timeout=20000)
        text = page.locator("#status").inner_text()
        if text != "Your turn.":
            return text
        page.locator(".col:not(:disabled)").nth(rng.randrange(page.locator(".col:not(:disabled)").count())).click()
    raise AssertionError("game did not end")


@pytest.mark.parametrize("first", ["you", "agent"])
def test_play_a_full_game(page, first):
    page.locator("input[name=sims][value='50']").check(force=True)
    page.locator(f"input[name=first][value={first}]").check(force=True)
    assert play_out(page, first) in ("The agent wins.", "You win.", "Draw.")
    you, agent = page.locator(".cell.you").count(), page.locator(".cell.agent").count()
    assert abs(you - agent) <= 1 and (you >= agent if first == "you" else agent >= you)
    assert re.fullmatch(r"[<>]?\d+%", page.locator("#win").inner_text())
    page.locator("#new").click()
    expect(page.locator(".cell.you")).to_have_count(0)


def test_every_checkpoint_replies_and_take_back_works(page):
    for i in range(len(MODELS)):
        page.locator(f"input[name=model][value='{i}']").check(force=True)
        page.locator(".col").nth(3).click()
        expect(page.locator(".cell.agent")).to_have_count(1, timeout=20000)
        page.locator("#undo").click()
        expect(page.locator(".cell.you, .cell.agent")).to_have_count(0)


def test_page_stays_responsive_while_thinking(page):
    page.locator("input[name=sims][value='800']").check(force=True)
    page.evaluate("""() => { window.gap = 0; let t = performance.now();
        (function f() { const n = performance.now(); gap = Math.max(gap, n - t); t = n; requestAnimationFrame(f); })(); }""")
    page.locator(".col").nth(3).click()
    expect(page.locator(".cell.agent")).to_have_count(1, timeout=30000)
    print("\nlongest frame gap while thinking:", page.evaluate("gap"), "ms")
    assert page.evaluate("gap") < 200


def test_clicks_during_thinking_are_ignored_and_new_game_interrupts(page):
    page.locator("input[name=sims][value='800']").check(force=True)
    page.locator(".col").nth(3).click()
    page.locator(".col").nth(2).click(force=True)
    assert page.locator(".cell.you").count() == 1
    page.locator("#new").click()
    page.wait_for_timeout(1500)
    assert page.locator(".cell.agent").count() == 0


def test_hints(page):
    page.locator("#hints").check()
    expect(page.locator("#mind-title")).to_have_text("Move 1: what it would do in your place")
    page.locator(".col").nth(0).click()
    expect(page.locator(".cell.agent")).to_have_count(1, timeout=20000)


def test_keyboard(page):
    page.locator(".col").nth(3).focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Enter")
    expect(page.locator(".col").nth(4).locator(".you")).to_have_count(1)


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_phone(browser, url, scheme):
    ctx = browser.new_context(viewport={"width": 360, "height": 740}, has_touch=True, is_mobile=True,
                              device_scale_factor=2, color_scheme=scheme)
    pg = ctx.new_page()
    pg.goto(url)
    expect(pg.locator("#status")).to_have_text("Your turn.")
    assert pg.evaluate("document.documentElement.scrollWidth") <= 360
    assert pg.locator(".col").first.bounding_box()["width"] >= 44
    pg.locator(".col").nth(3).tap()
    expect(pg.locator(".cell.agent")).to_have_count(1, timeout=20000)
    ctx.close()
