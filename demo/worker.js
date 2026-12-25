/* Runs the search off the page's thread.
   in:  {id, model: {file, ch, blocks}, moves: [columns], sims}
   out: {id, done, best, ms, ...search result}, several times per search */
"use strict";
importScripts("c4.js");
const searches = new Map();
let latest = 0;

async function searchFor(model) {
  if (!searches.has(model.file)) {
    searches.set(model.file, fetch(model.file).then(r => {
      if (!r.ok) throw new Error("could not load " + model.file);
      return r.arrayBuffer();
    }).then(buf => new C4.Search(new C4.Net(buf, model.ch, model.blocks))));
    searches.get(model.file).catch(() => searches.delete(model.file));
  }
  return searches.get(model.file);
}

const pause = () => new Promise(r => setTimeout(r, 0));

onmessage = async ({ data: job }) => {
  latest = job.id;
  if (!job.moves) return;             // cancel
  try {
    const s = await searchFor(job.model);
    if (job.id !== latest) return;
    const t0 = performance.now();
    s.start(C4.Board.from(job.moves));
    let last = t0;
    while (s.done < job.sims) {
      s.step();
      const now = performance.now();
      if (now - last > 60) {          // report, and let a newer job interrupt
        postMessage({ id: job.id, done: false, best: s.best(), ms: now - t0, ...s.result() });
        await pause();
        if (job.id !== latest) return;
        last = performance.now();
      }
    }
    postMessage({ id: job.id, done: true, best: s.best(), ms: performance.now() - t0, ...s.result() });
  } catch (e) {
    postMessage({ id: job.id, error: String(e.message || e) });
  }
};
