"""Static HTML review pages.

No framework and no CDN -- these are opened straight off disk with file://, so
anything fetched over the network would simply fail. Images are referenced by
relative path rather than inlined as data URIs, which keeps the page a few KB
instead of a few hundred MB.

The rejects page is a threshold tuner: it embeds the metrics for every analyzed
photo and re-evaluates the *same rule table* the Python filter uses, so moving a
slider shows exactly which photos that change would add or drop.
"""

from __future__ import annotations

import html
import json
import math
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .metrics import RULES, FaceMetrics, hard_reject

# A rejects gallery exists to judge whether thresholds are sane, and a sample
# per reason answers that. Rendering several thousand full-size originals would
# not, and would take a minute to paint.
MAX_REJECT_SAMPLES = 48

# Runner-ups per screen in the comparison, and so also the thumbnails a card
# shows before it says how many more there are. The page's script carries the
# same number; a test holds the two together.
PER_SCREEN = 4

# The most screens the contact sheet offers to spread a comparison over.
MAX_SCREENS = 4

# Metric fields the rules read, plus what the page needs to draw a tile.
_METRIC_FIELDS = sorted({field for rule in RULES for field in rule.fields} | {"detected"})

_CSS = """
:root { color-scheme: light dark; --bg:#faf9f7; --fg:#1a1a1a; --muted:#6b6b6b;
        --card:#fff; --line:#e2e0dc; --bad:#c0392b; --good:#1e8449; --wait:#b7791f;
        --pin:#2563c9;
        --tile:340px; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#16161a; --fg:#ececec; --muted:#9a9a9a; --card:#212127;
          --line:#33333b; --bad:#ff7a6b; --good:#5fd08a; --wait:#f0b429;
          --pin:#7fb0ff; }
}
* { box-sizing: border-box; }
body { margin:0; padding:24px; background:var(--bg); color:var(--fg);
       font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
h1 { font-size:20px; margin:0 0 4px; }
p.lede { color:var(--muted); margin:0 0 20px; max-width:66ch; }
.bar { position:sticky; top:0; z-index:5; background:var(--bg); padding:12px 0;
       border-bottom:1px solid var(--line); margin-bottom:20px; display:flex;
       gap:10px; align-items:center; flex-wrap:wrap; }
button { font:inherit; padding:7px 14px; border:1px solid var(--line);
         border-radius:7px; background:var(--card); color:var(--fg); cursor:pointer; }
button:hover { border-color:var(--muted); }
button[aria-pressed="true"] { border-color:var(--fg); font-weight:600; }
.count { color:var(--muted); }
.spacer { flex:1; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(var(--tile),1fr));
        gap:16px; align-items:start; }
figure { margin:0; background:var(--card); border:1px solid var(--line);
         border-radius:10px; overflow:hidden; position:relative; }
/* Frames are eye-aligned and identically sized, so the whole image is shown --
   never cropped to fill a cell, which would hide the very framing being judged. */
figure img { display:block; width:100%; height:auto; cursor:zoom-in; }
figcaption { padding:7px 9px; font-size:12px; color:var(--muted);
             display:flex; justify-content:space-between; align-items:center; gap:6px; }
figcaption button { padding:3px 9px; font-size:11px; border-radius:5px; }
/* A card's three buttons get a row of their own. Beside the date and the rank
   they do not fit the smallest tile, which is the size the sheet opens at. */
figure[data-bucket] figcaption { flex-wrap:wrap; }
figure[data-bucket] figcaption::after { content:""; flex-basis:100%; order:1; }
figure[data-bucket] figcaption button { order:2; flex:1; }
figure.rejected { outline:2px solid var(--bad); }
figure.rejected img { opacity:.35; }
figure.rejected::after { content:"rejected"; position:absolute; top:8px; left:8px;
  background:var(--bad); color:#fff; font-size:10px; padding:2px 6px; border-radius:4px; }
figure.pinned { outline:2px solid var(--pin); }
figure.pinned::after { content:"pinned"; position:absolute; top:8px; left:8px;
  background:var(--pin); color:#fff; font-size:10px; padding:2px 6px; border-radius:4px; }
textarea { width:100%; height:110px; font-family:ui-monospace,monospace; font-size:12px;
           margin-top:14px; background:var(--card); color:var(--fg);
           border:1px solid var(--line); border-radius:8px; padding:10px; }
h2 { font-size:15px; margin:28px 0 10px; border-top:1px solid var(--line); padding-top:18px; }
h2 span { color:var(--muted); font-weight:400; }

/* Threshold tuner */
#tuner { background:var(--card); border:1px solid var(--line); border-radius:12px;
         padding:16px 18px; margin-bottom:8px; }
.sliders { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr));
           gap:10px 24px; }
.slider { display:grid; grid-template-columns:1fr 150px 62px auto; gap:10px;
          align-items:center; font-size:13px; }
.slider .name { color:var(--muted); }
.slider output { font-variant-numeric:tabular-nums; text-align:right; }
.slider.changed .name { color:var(--fg); font-weight:600; }
.slider.changed output { color:var(--good); font-weight:600; }
.slider button { padding:2px 8px; font-size:11px; border-radius:5px; visibility:hidden; }
.slider.changed button { visibility:visible; }
input[type=range] { width:100%; accent-color:var(--fg); }
#summary { margin-top:16px; padding-top:14px; border-top:1px solid var(--line);
           display:flex; gap:22px; flex-wrap:wrap; font-size:14px; }
#summary b { font-size:17px; font-variant-numeric:tabular-nums; }
.delta-add { color:var(--good); }
.delta-drop { color:var(--bad); }
figure.added { outline:2px solid var(--good); }
figure.added::after { content:"would be added"; position:absolute; top:8px; left:8px;
  background:var(--good); color:#fff; font-size:10px; padding:2px 6px; border-radius:4px; }
figure.removed { outline:2px solid var(--bad); }
figure.removed::after { content:"would be dropped"; position:absolute; top:8px; left:8px;
  background:var(--bad); color:#fff; font-size:10px; padding:2px 6px; border-radius:4px; }
.empty { color:var(--muted); font-style:italic; padding:6px 0; }

/* Runner-ups for a bucket. Shown small: they exist to answer "what takes over if
   I drop this one", which a thumbnail settles, and the card promotes one to full
   size the moment you reject the pick. */
/* Two fixed columns rather than a row that divides itself up. The width of a
   cell is then a property of the card, not of how many runner-ups happen to be
   prepared: four fill the 2x2, three leave the last cell empty, one sits in the
   corner -- and every one of them is the same size it would be if there were
   four. A row of `flex:1 1 0` had the opposite behaviour, growing the pictures
   as alternates were dropped, so the same photo changed size between buckets.
   min-width:0 keeps an image from forcing its cell wider than the track. */
.alts { display:grid; grid-template-columns:repeat(2,1fr); gap:6px;
        padding:0 9px 9px; align-items:start; }
.alt { padding:0; border-radius:6px; overflow:hidden; min-width:0;
       line-height:0; border:1px solid var(--line); background:none; cursor:pointer; }
.alt img { width:100%; height:auto; cursor:pointer; }
.alt.gone { opacity:.3; border-color:var(--bad); }
.alt.now { border-color:var(--good); border-width:2px; }
/* Past one screen's worth the tray stops and says how many more there are:
   twelve runner-ups in two columns would make every card six rows taller to
   show photos that compare draws properly anyway. */
.alts .more { grid-column:1/-1; padding:3px 0; font-size:11px; border-radius:5px; }
/* A pin that does not lead its bucket: a later one does. */
.alt.pinned { border-color:var(--pin); }
figure .rank { font-variant-numeric:tabular-nums; }
figure.exhausted { outline:2px solid var(--bad); }
figure.exhausted img { opacity:.35; }
/* Every candidate on the card is rejected, but more photos in its bucket passed
   the filters than the page was given, and the next select promotes the best
   of them. Amber rather than red: the bucket is not lost, it has photos nobody
   has looked at yet. After .rejected, so it wins over it. */
figure.waiting { outline:2px solid var(--wait); }
figure.waiting img { opacity:.35; }
figure.waiting::after { content:"more to see"; position:absolute; top:8px; left:8px;
  background:var(--wait); color:#1a1a1a; font-size:10px; padding:2px 6px;
  border-radius:4px; }
.notice { border:1px solid var(--wait); border-left-width:4px; border-radius:8px;
          padding:10px 12px; margin:0 0 16px; max-width:80ch; }

/* Full-size viewer. Every frame is the same size, so stepping through with the
   arrow keys holds the image still and turns the sequence into a flipbook --
   which is the only practical way to see alignment jitter. */
#viewer[hidden] { display:none; }
#viewer { position:fixed; inset:0; z-index:50; background:rgba(0,0,0,.92);
          display:flex; flex-direction:column; align-items:center;
          justify-content:center; gap:14px; padding:20px; }
#viewer .stage { display:flex; gap:18px; align-items:center; justify-content:center;
                 max-width:100%; min-height:0; }
#viewer img { max-width:min(100%,1000px); max-height:82vh; object-fit:contain;
              border-radius:6px; min-width:0; }
/* Why this photo was filed where it was: every check, its measurement and the
   current threshold. The category alone cannot say which slider to move --
   looking_away is two checks, and a photo can fail several at once. */
#viewer-details[hidden] { display:none; }
#viewer-details { flex:none; width:360px; max-height:82vh; overflow:auto;
                  background:#1d1d22; color:#e8e8e8; border-radius:8px;
                  padding:12px 14px; font-size:12px; }
#viewer-details h3 { margin:0 0 4px; font-size:14px; }
#viewer-details p { margin:0 0 10px; color:#a8a8a8; }
#viewer-details table { width:100%; border-collapse:collapse; }
#viewer-details td { padding:4px 4px; border-top:1px solid #ffffff14;
                     vertical-align:top; font-variant-numeric:tabular-nums; }
#viewer-details td.num { text-align:right; white-space:nowrap; }
#viewer-details .why { display:block; color:#8a8a8a; font-size:11px; }
#viewer-details tr.fail td { color:#ff7a6b; background:#ff7a6b1a; font-weight:600; }
#viewer-details tr.fail .why { color:#ff7a6b; font-weight:400; }
#viewer-details tr.skip td { color:#777; }
@media (max-width:800px) {
  #viewer .stage { flex-direction:column; }
  #viewer img { max-height:38vh; }
  #viewer-details { width:100%; max-height:44vh; }
}
#viewer .meta { color:#f0f0f0; font-size:13px; display:flex; gap:16px;
                align-items:center; flex-wrap:wrap; justify-content:center; }
#viewer .meta kbd { background:#ffffff22; border:1px solid #ffffff33;
                    border-radius:4px; padding:1px 6px; font-size:11px; }
#viewer.rejected img { outline:3px solid var(--bad); }

/* Side-by-side comparison of a bucket's runner-ups. The tray answers "is there
   a better one in here"; past a thumbnail that question needs them large and
   next to each other, because the differences that decide it -- a half-closed
   eye, which way the head is turned -- do not survive 46px. Above the viewer's
   z-index so opening it from there lands on top rather than behind. */
#compare[hidden] { display:none; }
#compare { position:fixed; inset:0; z-index:60; background:rgba(0,0,0,.94);
           display:flex; flex-direction:column; gap:12px; padding:20px; }
#compare .head { color:#f0f0f0; font-size:13px; display:flex; gap:16px;
                 align-items:center; flex-wrap:wrap; justify-content:center; }
#compare .head kbd { background:#ffffff22; border:1px solid #ffffff33;
                     border-radius:4px; padding:1px 6px; font-size:11px; }
/* Two columns, so each screen's four land as the 2x2 they were asked for and any
   other count still pairs up rather than becoming a strip. The same rules draw
   the extra screens: their page carries this stylesheet too.
   min-height:0 on both
   the track and the cell is what lets the images shrink to fit the screen
   instead of pushing the grid taller than the viewport. */
#compare .pane { flex:1; min-height:0; display:grid; gap:12px;
                 grid-template-columns:repeat(2,1fr); grid-auto-rows:1fr; }
/* The pin sits on the photo but beside its button, not inside it: a button
   within a button is not something every browser delivers clicks to. */
#compare .slot { position:relative; min-width:0; min-height:0; display:flex; }
#compare .slot .pin { position:absolute; top:10px; right:10px; padding:4px 12px;
                      background:#000a; color:#f0f0f0; border-color:#ffffff66; }
#compare .slot .pin:hover { border-color:#fff; }
#compare .slot .pin.on { background:var(--pin); color:#fff; }
#compare .choice { flex:1; min-width:0; padding:0; min-height:0; display:flex; flex-direction:column;
                   gap:6px; background:none; cursor:pointer; border-radius:8px;
                   border:2px solid #ffffff22; overflow:hidden; color:#f0f0f0;
                   font:inherit; }
#compare .choice:hover, #compare .choice:focus-visible { border-color:#fff; }
#compare .choice img { width:100%; flex:1; min-height:0; object-fit:contain; }
#compare .choice .cap { padding:0 8px 6px; font-size:12px; display:flex;
                        gap:8px; justify-content:center; align-items:center; }
#compare .choice.gone { opacity:.4; }
#compare .choice.gone .cap::after { content:"rejected"; color:var(--bad); }
#compare .choice.now { border-color:var(--good); }
#compare .choice.now .cap::after { content:"current pick"; color:var(--good); }
"""

# One screen of a comparison, drawn from plain data. Shared by the contact sheet
# and the screen page it opens on other monitors, so every screen is drawn by
# the same code from the same cells and none can show a photo differently.
_DRAW_JS = """
function drawScreen(box, text, hint, cells) {
  box.innerHTML = '';
  const head = document.createElement('div');
  head.className = 'head';
  const label = document.createElement('span');
  label.textContent = text;
  head.appendChild(label);
  if (hint) {
    const keys = document.createElement('span');
    keys.innerHTML = hint;
    head.appendChild(keys);
  }
  box.appendChild(head);
  if (!cells) { return; }
  const pane = document.createElement('div');
  pane.className = 'pane';
  cells.forEach(c => {
    const cell = document.createElement('button');
    cell.type = 'button';
    cell.className = 'choice';
    cell.dataset.choose = c.id;
    if (c.gone) { cell.classList.add('gone'); }
    if (c.now) { cell.classList.add('now'); }
    const img = document.createElement('img');
    img.src = c.src;
    img.alt = '';
    const cap = document.createElement('span');
    cap.className = 'cap';
    cap.textContent = c.label;
    cell.appendChild(img);
    cell.appendChild(cap);
    const pin = document.createElement('button');
    pin.type = 'button';
    pin.className = c.pinned ? 'pin on' : 'pin';
    pin.dataset.pin = c.id;
    pin.textContent = c.pinned ? 'unpin' : 'pin';
    const slot = document.createElement('div');
    slot.className = 'slot';
    slot.appendChild(cell);
    slot.appendChild(pin);
    pane.appendChild(slot);
  });
  box.appendChild(pane);
}
"""

# The screen page: an extra monitor's share of a comparison. It holds no state
# and makes no decision -- the contact sheet that opened it sends what to draw,
# and it sends back what was clicked or pressed.
_SCREEN_JS = """
const box = document.getElementById('compare');
const screen = Number(location.hash.slice(1));
document.title = 'grow-up — screen ' + screen;
let orphaned = false;

function send(kind, extra) {
  const sheet = window.opener;
  if (sheet && !sheet.closed) {
    sheet.postMessage(Object.assign({growUp: true, kind: kind, screen: screen}, extra || {}), '*');
  }
}

// Said every second, not once: the sheet may still be loading, or be a fresh
// load after `select && align` that has never heard of this window, and a
// message sent while nothing listens is simply lost. A sheet that already has
// this window ignores it. Not left to the sheet to say it is going -- a message
// sent while a page unloads did not arrive.
function announce() {
  const sheet = window.opener;
  if (sheet && !sheet.closed) { send('ready'); return; }
  if (orphaned) { return; }
  orphaned = true;
  // Its sheet closed, or never had one -- opened straight off disk.
  drawScreen(box, 'No contact sheet is connected to this window. Close it, ' +
    'and choose screens on contact-sheet.html instead.', '', null);
}
setInterval(announce, 1000);
announce();

window.addEventListener('message', ev => {
  const msg = ev.data;
  if (ev.source !== window.opener || !msg || msg.growUp !== true) { return; }
  if (msg.kind === 'paint') { drawScreen(box, msg.text, msg.hint, msg.cells); }
});

document.addEventListener('click', ev => {
  const choice = ev.target.closest && ev.target.closest('[data-choose]');
  const pin = ev.target.closest && ev.target.closest('[data-pin]');
  if (pin) {
    send('pin', {id: pin.dataset.pin});
    if (window.opener) { window.opener.focus(); }
  } else if (choice) {
    send('choose', {id: choice.dataset.choose});
    // The choice ends the decision and the sheet is where the next one starts.
    // Browsers may decline to move focus; then it is one click.
    if (window.opener) { window.opener.focus(); }
  } else if (ev.target === box) {
    send('close');
  }
});
document.addEventListener('keydown', ev => send('key', {key: ev.key}));
window.addEventListener('pagehide', () => send('gone'));
"""

# Viewer plus manual rejection. Uses event delegation throughout so it keeps
# working over grids the tuner re-renders.
_JS = _DRAW_JS + """
// Seeded from rejects.json by the page writer. Without this the set would start
// empty on every regeneration, and the next download -- which replaces the whole
// file -- would silently un-reject everything decided before it.
const seed = document.getElementById('rejected-seed');
const rejected = new Set(seed ? JSON.parse(seed.textContent) : []);
// Kept first in their buckets by hand, oldest pin first. Seeded for the same
// reason. No photo is ever in both sets: a pin takes a rejection back, and a
// rejection takes the pin off.
const pinSeed = document.getElementById('pinned-seed');
const pinned = new Set(pinSeed ? JSON.parse(pinSeed.textContent) : []);
const viewer = document.getElementById('viewer');
const viewerImg = document.getElementById('viewer-img');
const viewerMeta = document.getElementById('viewer-meta');
const viewerDetails = document.getElementById('viewer-details');
// Rejecting and comparing only exist on the contact sheet. The rejects page
// shares this viewer, and advertising keys that do nothing there -- or that
// mark a photo in a set it has no way to save -- is worse than no hint.
const curating = Boolean(viewer && viewer.dataset.curate === 'true');
// Set by the tuner to explain a photo; the contact sheet leaves it unset.
let describe = null;
let order = [];
let current = -1;

function allFigures() { return [...document.querySelectorAll('figure[data-id]')]; }

function changed() {
  syncRejected();
  if (current >= 0) { paintViewer(); }
  render();
}

function toggleId(id) {
  if (rejected.has(id)) { rejected.delete(id); }
  else { rejected.add(id); pinned.delete(id); }
  changed();
}

function toggle(fig) { toggleId(fig.dataset.id); }

// Taken out first, so that pinning again makes it the latest pin: a set keeps
// the order things went in, and that order is what decides between two pins.
function setPin(id) {
  rejected.delete(id);
  pinned.delete(id);
  pinned.add(id);
}

function togglePin(id) {
  if (pinned.has(id)) { pinned.delete(id); } else { setPin(id); }
  changed();
}

// Each bucket's candidates, best first. Rejecting the current pick shows the
// next one immediately, so the grid always reflects the video the pipeline would
// produce -- otherwise judging a replacement costs a full re-run per rejection.
const bucketsEl = document.getElementById('buckets');
const BUCKETS = bucketsEl ? JSON.parse(bucketsEl.textContent) : [];
const byBucket = new Map(BUCKETS.map(b => [b.bucket, b.candidates]));
// Photos in each bucket that passed the filters but are not on this page; null
// when the selection predates `select` counting them.
const unseen = new Map(BUCKETS.map(b => [b.bucket, b.more]));

// The candidates that `select` would rank ahead of this one without any pins.
function aheadOf(candidates, one) {
  return candidates.filter(c => c.unpinned !== null && c.unpinned < one.unpinned);
}

// Whether this photo can lead its bucket without a pin, once those ahead of it
// are rejected. Not if the filters reject it, and not if there are more ahead of
// it than this page holds: a pin can bring up a photo from far down its bucket,
// and with the pin off it goes back there, behind photos nobody has seen.
function standsAlone(candidates, one) {
  return one.unpinned !== null && aheadOf(candidates, one).length === one.unpinned;
}

// The photo `select` would put first in a bucket, given what is rejected and
// pinned on this page, or null when it is none of these.
function leaderOf(candidates) {
  const pins = [...pinned].map(id => candidates.find(c => c.id === id)).filter(Boolean);
  if (pins.length) { return pins[pins.length - 1]; }
  const best = candidates.filter(c => c.unpinned !== null && !rejected.has(c.id))
    .sort((a, b) => a.unpinned - b.unpinned)[0];
  return best && standsAlone(candidates, best) ? best : null;
}

// What a bucket's card shows. The page holds the pick and its runner-ups;
// `select` holds the whole bucket and gives it to the best photo with no
// reject reason. So rejecting every candidate here empties the bucket only
// when nothing else passed the filters -- otherwise the next encode puts in a
// photo this page never showed, and calling the bucket empty hid exactly that.
// Pure, so the test suite can run it under node.
function bucketState(bucket) {
  const candidates = candidatesFor(bucket);
  const more = unseen.get(bucket);
  // Not `more >= 0`: null passes that in JavaScript.
  const known = typeof more === 'number';
  const leader = leaderOf(candidates);
  const pick = leader || candidates[0];
  const index = candidates.indexOf(leader);
  const out = !leader;
  const pin = !out && pinned.has(leader.id);
  return {
    bucket: bucket, pick: pick, index: index, more: more,
    empty: out && known && more === 0,
    waiting: out && known && more > 0,
    unknown: out && !known,
    label: pin ? 'pinned'
      : index > 0 ? 'promoted #' + (index + 1)
      : !out ? '#' + pick.seq
      : !known ? 'all rejected'
      : more === 0 ? 'bucket empty'
      : more + ' more after re-run',
  };
}

// The advice for those buckets, said once at the top and naming them: whether
// to look before encoding is a decision about the run, and the cards it is
// about may be a long scroll away.
function moreNotice(states) {
  const flagged = states.filter(s => s.waiting || s.unknown);
  if (!flagged.length) { return ''; }
  const one = flagged.length === 1;
  const names = flagged.map(s => s.bucket).join(', ');
  const subject = (one ? names + ' has' : flagged.length + ' buckets (' + names + ') have') +
    ' every photo on this page rejected';
  const advice = ' download rejects.json into this directory, run ' +
    '`grow-up select && grow-up align`, and reload this page.';
  if (flagged.every(s => s.waiting)) {
    return subject + ', but more passed the filters. The next `grow-up select` hands ' +
      (one ? 'it' : 'each') + ' to the best of those, and `grow-up encode` would put ' +
      'that photo in the video without your having seen it. To see them here first,' +
      advice;
  }
  return subject + '. This page was written before select counted what else passed ' +
    'the filters, so the next `grow-up select` may hand ' + (one ? 'it' : 'them') +
    ' to a photo you have not seen, and `grow-up encode` would put that in the video. ' +
    'To see what is left first,' + advice;
}

function promoteBuckets() {
  const states = [];
  document.querySelectorAll('figure[data-bucket]').forEach(fig => {
    const state = bucketState(fig.dataset.bucket);
    const pick = state.pick;
    if (!pick) { return; }
    states.push(state);

    fig.dataset.id = pick.id;
    fig.dataset.label = pick.date + '  #' + pick.seq;
    const img = fig.querySelector('img');
    if (img.getAttribute('src') !== pick.src) { img.setAttribute('src', pick.src); }
    const when = fig.querySelector('.when');
    if (when) { when.textContent = pick.date; }

    const rank = fig.querySelector('.rank');
    if (rank) { rank.textContent = state.label; }
    fig.classList.toggle('exhausted', state.empty);
    fig.classList.toggle('waiting', state.waiting);

    // Dim an alternate that is itself rejected, so the tray shows what is left.
    fig.querySelectorAll('.alt').forEach(alt => {
      alt.classList.toggle('gone', rejected.has(alt.dataset.alt));
      alt.classList.toggle('now', alt.dataset.alt === pick.id);
      alt.classList.toggle('pinned', pinned.has(alt.dataset.alt));
    });
  });

  const note = document.getElementById('more-note');
  if (note) {
    note.textContent = moreNotice(states);
    note.hidden = !note.textContent;
  }
}

function syncRejected() {
  promoteBuckets();
  allFigures().forEach(fig => {
    // A bucket card shows whichever candidate survives, so it is only "rejected"
    // when every one of them is.
    const candidates = byBucket.get(fig.dataset.bucket);
    const on = candidates ? candidates.every(c => rejected.has(c.id))
                          : rejected.has(fig.dataset.id);
    fig.classList.toggle('rejected', on);
    // By class, not position: a card with runner-ups has its compare button
    // first, and relabelling "the first button" turned it into a second reject.
    const btn = fig.querySelector('figcaption button.reject');
    if (btn) { btn.textContent = rejected.has(fig.dataset.id) ? 'keep' : 'reject'; }
    fig.classList.toggle('pinned', pinned.has(fig.dataset.id));
    const pin = fig.querySelector('figcaption button.pin');
    if (pin) { pin.textContent = pinned.has(fig.dataset.id) ? 'unpin' : 'pin'; }
  });
}

function paintViewer() {
  const fig = order[current];
  if (!fig) { return; }
  viewerImg.src = fig.querySelector('img').getAttribute('src');
  viewer.classList.toggle('rejected', rejected.has(fig.dataset.id));
  viewerMeta.innerHTML = '';
  const label = document.createElement('span');
  label.textContent = (fig.dataset.label || '') + '  ' + (current + 1) + ' / ' +
    order.length + (rejected.has(fig.dataset.id) ? '  — rejected'
      : pinned.has(fig.dataset.id) ? '  — pinned' : '');
  const hint = document.createElement('span');
  hint.innerHTML = '<kbd>&larr;</kbd> <kbd>&rarr;</kbd> step &nbsp; ' +
    (curating ? '<kbd>r</kbd> reject &nbsp; <kbd>p</kbd> pin &nbsp; ' : '') +
    (curating && candidatesFor(fig.dataset.bucket).length > 1
      ? '<kbd>c</kbd> compare &nbsp; ' : '') +
    '<kbd>esc</kbd> close';
  viewerMeta.appendChild(label);
  viewerMeta.appendChild(hint);
  if (viewerDetails) {
    viewerDetails.innerHTML = '';
    const panel = describe ? describe(fig.dataset.id) : null;
    if (panel) { viewerDetails.appendChild(panel); }
    viewerDetails.hidden = !panel;
  }
}

function openAt(index) {
  if (!order.length) { return; }
  current = (index + order.length) % order.length;
  viewer.hidden = false;
  paintViewer();
}

function closeViewer() { viewer.hidden = true; current = -1; }

// -- comparing a bucket's runner-ups -------------------------------------- //

const compare = document.getElementById('compare');
let comparing = null;

function candidatesFor(bucket) { return byBucket.get(bucket) || []; }

// Choosing a runner-up means dropping everything ranked ahead of it. That is
// exactly what `select` will do on the next run -- it takes the best candidate
// with no reject reason. It is the softer of the two ways to have a photo: a
// better one taken later still takes the bucket, which a pin does not allow.
function chooseCandidate(bucket, id) {
  const candidates = candidatesFor(bucket);
  const target = candidates.find(c => c.id === id);
  if (!target) { return; }
  // No rejection gets a photo past a pin, short of rejecting the pinned one --
  // the last photo anybody means to drop. So here a choice is a pin, the latest
  // one, and taking it off gives the bucket back to the pin before it. The same
  // where rejecting all it can see would still not bring this photo up.
  if (candidates.some(c => pinned.has(c.id)) || !standsAlone(candidates, target)) {
    setPin(id);
    syncRejected();
    render();
    paintCompare();
    return;
  }
  // The bucket ends up with exactly the photos ahead of the choice rejected:
  // choosing runner-up n rejects n, however many picks came before it. Only
  // adding left an earlier pick's rejections behind, so choosing #3 and then
  // #1 kept #2 rejected too. Clearing everything from the choice on is also
  // how picking a photo that was itself rejected takes it back.
  const ahead = aheadOf(candidates, target);
  candidates.forEach(c => {
    if (ahead.includes(c)) { rejected.add(c.id); } else { rejected.delete(c.id); }
  });
  syncRejected();
  render();
  paintCompare();
}

// Four runner-ups to a screen: the 2x2 the comparison was built around,
// repeated rather than shrunk, because what decides it -- a half-closed eye,
// which way the head is turned -- is what goes first when the photos get
// smaller. More runner-ups than screens means pages, never smaller pictures.
const PER_SCREEN = 4;
// Which page of them is up when the screens cannot hold them all.
let comparePage = 0;

// Which runner-ups each screen shows, as [start, end) into the bucket's list:
// the sheet first, then each extra window, four apiece, and what does not fit
// on a later page. Every runner-up lands on exactly one screen of one page, so
// having more photos than monitors can hide none of them. Pure, so the test
// suite can run it under node.
function spreadAcross(count, across, page) {
  const groups = Math.max(1, Math.ceil(count / PER_SCREEN));
  const pages = Math.max(1, Math.ceil(groups / across));
  const at = ((page % pages) + pages) % pages;
  const slices = [];
  for (let s = 0; s < across; s++) {
    const start = Math.min(count, (at * across + s) * PER_SCREEN);
    slices.push([start, Math.min(count, start + PER_SCREEN)]);
  }
  return {pages: pages, page: at, slices: slices};
}

// One screen's runner-ups as plain data, for drawScreen. Numbered by place in
// the whole bucket, so a photo carries the same number on whichever screen or
// page it turns up.
function cellsFor(spares, slice, pick) {
  return spares.slice(slice[0], slice[1]).map((spare, i) => ({
    id: spare.id, src: spare.src, label: (slice[0] + i + 1) + '.  ' + spare.date,
    gone: rejected.has(spare.id), now: Boolean(pick) && spare.id === pick.id,
    pinned: pinned.has(spare.id),
  }));
}

function paintCompare() {
  if (!compare || comparing === null) { return; }
  const spares = candidatesFor(comparing).slice(1);
  const state = bucketState(comparing);
  const pick = state.index < 0 ? null : state.pick;
  const others = liveExtras();
  const spread = spreadAcross(spares.length, 1 + others.length, comparePage);
  comparePage = spread.page;

  // A page's runner-ups are one unbroken run, so its keys are a range -- and
  // stop at 9. Past that it is a click, which is all the rest needs.
  const shown = spread.slices.filter(s => s[1] > s[0]);
  const from = shown.length ? shown[0][0] + 1 : 0;
  const to = shown.length ? Math.min(9, shown[shown.length - 1][1]) : 0;
  const hint = (from && from <= to
      ? '<kbd>' + from + '</kbd>' + (to > from ? '…<kbd>' + to + '</kbd>' : '') + ' choose'
      : 'click to choose')
    + (spread.pages > 1 ? ' &nbsp; <kbd>&larr;</kbd> <kbd>&rarr;</kbd> more' : '')
    + ' &nbsp; <kbd>esc</kbd> close';
  const label = spares.length + ' runner-up' + (spares.length === 1 ? '' : 's')
    + ' for ' + comparing + (pick ? '  —  showing ' + pick.date : '  —  ' + state.label)
    + (spread.pages > 1 ? '  —  page ' + (spread.page + 1) + ' of ' + spread.pages : '');

  drawScreen(compare, label, hint, cellsFor(spares, spread.slices[0], pick));
  others.forEach((screen, i) => {
    const slice = spread.slices[i + 1];
    const count = slice[1] - slice[0];
    const text = 'Screen ' + screen.n + '  —  ' + (count
      ? (count === 1 ? 'runner-up ' + slice[1]
                     : 'runner-ups ' + (slice[0] + 1) + '–' + slice[1])
        + ' of ' + spares.length + ' for ' + comparing
      : 'nothing more for ' + comparing + (spread.pages > 1 ? ' on this page' : ''));
    tell(screen, text, hint, count ? cellsFor(spares, slice, pick) : null);
  });
}

function openCompare(bucket) {
  if (!compare || candidatesFor(bucket).length < 2) { return; }
  // A window closed by hand comes back here, on a click, which is the only
  // time a browser lets a page open one.
  attachScreens();
  comparing = bucket;
  comparePage = 0;
  compare.hidden = false;
  paintCompare();
}

function closeCompare() {
  if (!compare) { return; }
  compare.hidden = true;
  comparing = null;
  comparePage = 0;
  liveExtras().forEach(screen => idle(screen));
}

function turnPage(step) {
  comparePage += step;
  paintCompare();
}

function onScreen(index) {
  const count = candidatesFor(comparing).length - 1;
  const spread = spreadAcross(count, 1 + liveExtras().length, comparePage);
  return spread.slices.some(s => index >= s[0] && index < s[1]);
}

// The keys of every screen -- the sheet's own and each extra window's, which
// forwards them here -- so a key means the same wherever the focus is.
function compareKey(ev) {
  if (ev.key === 'Escape') { closeCompare(); return; }
  if (ev.key === 'ArrowRight') { turnPage(1); return; }
  if (ev.key === 'ArrowLeft') { turnPage(-1); return; }
  const n = Number(ev.key);
  if (n >= 1 && n <= 9) {
    const spares = candidatesFor(comparing).slice(1);
    // Only a runner-up on a screen right now. With more photos than screens,
    // the key for one on another page would choose a photo nobody is looking at.
    if (spares[n - 1] && onScreen(n - 1)) { choose(spares[n - 1].id); }
  }
}

// -- extra screens --------------------------------------------------------- //
// A comparison can spread over several monitors, one window each, showing the
// screen page written beside this one. That page decides nothing: it draws
// what it is sent and sends back what is clicked or pressed, so the
// rejections, the choice and its rule stay here, once. It is a page of its
// own, talking by postMessage, because over file:// every load is an origin
// of its own -- a window this page drew into directly is closed to it again
// after a reload, which is exactly when it is needed.
// Anything able to message this page is a window it opened, or one that opened
// it, and no message does more than a click on this page could.

const note = document.getElementById('screens-note');
const screenButtons = [...document.querySelectorAll('[data-screens]')];
const mostScreens = Math.max(1, ...screenButtons.map(b => Number(b.dataset.screens)));
let screens = 1;
// Set by a click on a screens button. Until then the windows that announce
// themselves after a reload are the count, so nothing needs storing; after it,
// the click is, and a window beyond it is closed rather than obeyed.
let screensChosen = false;
// extras[i] is screen i + 2: {win, n, ready}.
const extras = [];

function liveExtras() {
  return extras.slice(0, screens - 1).filter(s => s && s.ready && !s.win.closed);
}

function tell(screen, text, hint, cells) {
  screen.win.postMessage(
    {growUp: true, kind: 'paint', text: text, hint: hint, cells: cells}, '*');
}

function idle(screen) {
  tell(screen, 'Screen ' + screen.n + ' of the contact sheet. Move this window to ' +
    'its monitor and make it full screen; runner-ups appear here when you compare.',
    '', null);
}

// Opens the windows for screens 2..n that are not already open. Only ever from
// a click or a key: browsers open a window for nothing else, and some for only
// one per click -- so whatever stays shut is named, and the next click opens
// the next. A window opened here counts once its page says it is ready.
function attachScreens() {
  if (!note) { return; }
  const missing = [];
  for (let n = 2; n <= screens; n++) {
    const known = extras[n - 2];
    if (known && !known.win.closed) { continue; }
    const win = window.open(note.dataset.page + '#' + n, 'grow-up-screen-' + n,
                            'popup,width=960,height=720');
    extras[n - 2] = win ? {win: win, n: n, ready: false} : null;
    if (!win) { missing.push(n); }
  }
  note.textContent = missing.length
    ? 'screen ' + missing.join(' and ') + ' did not open: click ' + screens +
      ' again, or allow pop-ups for this page'
    : '';
}

function setScreens(n) {
  screens = n;
  screensChosen = true;
  // Close what is no longer asked for: a window left over from three screens
  // would otherwise sit there looking like part of the comparison.
  extras.splice(n - 1).forEach(s => { if (s && !s.win.closed) { s.win.close(); } });
  attachScreens();
  pressScreens();
  paintCompare();
}

function pressScreens() {
  screenButtons.forEach(b => b.setAttribute(
    'aria-pressed', String(Number(b.dataset.screens) === screens)));
}

function onScreenMessage(ev) {
  const msg = ev.data;
  if (!msg || msg.growUp !== true || !ev.source) { return; }
  const n = Number(msg.screen);
  if (!(n >= 2)) { return; }
  if (msg.kind === 'ready') {
    const known = extras[n - 2];
    if (known && known.ready && known.win === ev.source) { return; }
    // From a sheet that offered more screens than this one, or one more than
    // the screens button now in force: not part of this comparison.
    if (n > mostScreens || (n > screens && screensChosen)) { ev.source.close(); return; }
    if (n > screens) { screens = n; pressScreens(); }
    extras[n - 2] = {win: ev.source, n: n, ready: true};
    if (comparing !== null) { paintCompare(); } else { idle(extras[n - 2]); }
    return;
  }
  const screen = extras[n - 2];
  if (!screen || screen.win !== ev.source) { return; }
  if (msg.kind === 'gone') {
    // Closed or reloaded by hand: its four move to a page the remaining
    // screens can show, instead of vanishing with the window.
    extras[n - 2] = null;
    paintCompare();
    return;
  }
  if (comparing === null) { return; }
  const spares = candidatesFor(comparing).slice(1);
  const shown = spares.some(s => s.id === msg.id);
  if (msg.kind === 'choose' && shown) { choose(msg.id); }
  else if (msg.kind === 'pin' && shown) { pinCompared(msg.id); }
  else if (msg.kind === 'key') { compareKey({key: String(msg.key)}); }
  else if (msg.kind === 'close') { closeCompare(); }
}

// A reload after `select && align` leaves the windows where they were put; they
// keep announcing themselves, so the new page takes them back without a click.
window.addEventListener('message', onScreenMessage);

// A choice is the end of the decision, so it goes straight back to the sheet.
// Compare can be opened from the full-size viewer (c), and closing only the
// overlay left that viewer standing, one Escape short of where you started.
function choose(id) {
  chooseCandidate(comparing, id);
  closeCompare();
  closeViewer();
}

// Pinning settles the bucket as a choice does. Taking a pin off opens the
// question again, so that stays in the comparison.
function pinCompared(id) {
  togglePin(id);
  if (pinned.has(id)) { closeCompare(); closeViewer(); } else { paintCompare(); }
}

document.addEventListener('click', ev => {
  const pin = ev.target.closest && ev.target.closest('[data-pin]');
  if (pin && comparing !== null) { pinCompared(pin.dataset.pin); return; }
  const choice = ev.target.closest && ev.target.closest('[data-choose]');
  if (choice && comparing !== null) { choose(choice.dataset.choose); return; }

  // A thumbnail in the tray toggles that candidate, not the card's current pick,
  // so a runner-up you can already see is bad can be dropped in the same pass.
  const alt = ev.target.closest && ev.target.closest('.alt');
  if (alt) { ev.stopPropagation(); toggleId(alt.dataset.alt); return; }

  const fig = ev.target.closest && ev.target.closest('figure[data-id]');
  if (!fig) { return; }
  if (ev.target.classList && ev.target.classList.contains('compare-open')) {
    ev.stopPropagation();
    openCompare(fig.dataset.bucket);
    return;
  }
  if (ev.target.classList && ev.target.classList.contains('pin')) {
    ev.stopPropagation();
    togglePin(fig.dataset.id);
    return;
  }
  if (ev.target.tagName === 'BUTTON') { ev.stopPropagation(); toggle(fig); return; }
  if (ev.target.tagName === 'IMG') {
    order = allFigures();
    openAt(order.indexOf(fig));
  }
});

if (viewer) {
  viewer.addEventListener('click', ev => { if (ev.target === viewer) { closeViewer(); } });
}
if (compare) {
  compare.addEventListener('click', ev => { if (ev.target === compare) { closeCompare(); } });
}

document.addEventListener('keydown', ev => {
  // Compare sits above the viewer, so it answers for the keyboard first --
  // otherwise Escape would close the thing underneath the one you are looking at.
  if (compare && !compare.hidden) { compareKey(ev); return; }
  if (!viewer || viewer.hidden) { return; }
  if (ev.key === 'Escape') { closeViewer(); }
  else if (ev.key === 'ArrowRight') { openAt(current + 1); }
  else if (ev.key === 'ArrowLeft') { openAt(current - 1); }
  else if (!curating) { return; }
  else if (ev.key === 'c' || ev.key === 'C') {
    const fig = order[current];
    if (fig) { openCompare(fig.dataset.bucket); }
  }
  else if (ev.key === 'r' || ev.key === 'R') { toggle(order[current]); }
  else if (ev.key === 'p' || ev.key === 'P') { togglePin(order[current].dataset.id); }
});

document.querySelectorAll('[data-tile]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.documentElement.style.setProperty('--tile', btn.dataset.tile);
    document.querySelectorAll('[data-tile]').forEach(
      other => other.setAttribute('aria-pressed', String(other === btn)));
  });
});

screenButtons.forEach(btn => {
  btn.addEventListener('click', () => setScreens(Number(btn.dataset.screens)));
});
pressScreens();

function payload() {
  return JSON.stringify({rejected: [...rejected], pinned: [...pinned]}, null, 2);
}
function render() {
  const counter = document.getElementById('n');
  if (counter) { counter.textContent = rejected.size; }
  const pins = document.getElementById('pins');
  if (pins) { pins.textContent = pinned.size; }
  const out = document.getElementById('out');
  if (out) { out.value = payload(); }
}

const save = document.getElementById('save');
if (save) {
  save.addEventListener('click', () => {
    const blob = new Blob([payload()], {type: 'application/json'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'rejects.json';
    a.click();
  });
}
const clear = document.getElementById('clear');
if (clear) {
  clear.addEventListener('click', () => { rejected.clear(); syncRejected(); render(); });
}
// Painted once on load, not only on the first click. The server draws every
// card at its top candidate, which is wrong as soon as rejects.json names one
// that `select` has not yet seen -- and then neither the promotion nor the
// warning about a bucket's unseen photos appeared until something was clicked.
syncRejected();
render();
"""

# The filter itself, mirroring `metrics.violates` / `metrics.hard_reject` rule for
# rule. Kept pure -- no DOM, all inputs as arguments -- so the test suite can run
# it under node against the same fixtures as the Python implementation and prove
# the two agree. A preview that disagreed with the pipeline would be worse than
# no preview at all.
_FILTER_JS = """
function violates(rule, m, limits) {
  const values = rule.fields.map(f => m[f]);
  if (rule.op === 'flag') { return Boolean(values[0]) && !limits[rule.limit]; }
  const present = values.filter(v => v !== null && v !== undefined);
  if (!present.length || !(rule.limit in limits)) { return false; }
  const limit = limits[rule.limit];
  if (rule.op === 'gt') { return present[0] > limit; }
  if (rule.op === 'lt') { return present[0] < limit; }
  if (rule.op === 'abs_gt') { return Math.abs(present[0]) > limit; }
  if (rule.op === 'max_gt') { return Math.max.apply(null, present) > limit; }
  return false;
}

function rejectReason(m, limits) {
  if (!m.detected) { return 'no_face_detected'; }
  for (const rule of RULES) { if (violates(rule, m, limits)) { return rule.reason; } }
  return null;
}

// Every check, not just the first failure, for the viewer's explanation. The
// verdict on each row is violates() itself, so the panel cannot disagree with
// the grouping -- only the first failing row names the category, and a photo
// stays rejected until every failing row is relaxed.
function breakdown(m, limits) {
  let decided = false;
  return RULES.map(rule => {
    const values = rule.fields.map(f => m[f]);
    const failed = Boolean(m.detected) && violates(rule, m, limits);
    const decides = failed && !decided;
    if (failed) { decided = true; }
    return {reason: rule.reason, label: rule.label, op: rule.op, limit: rule.limit,
            fields: rule.fields, values: values, threshold: limits[rule.limit],
            measured: values.some(v => v !== null && v !== undefined),
            failed: failed, decides: decides};
  });
}
"""

# Threshold tuner UI. Interprets RULES, which is the same table
# `metrics.hard_reject` walks.
_TUNER_JS = """
const limits = Object.assign({}, BASE_LIMITS);

function tile(asset, extraClass) {
  if (!asset.path) { return ''; }
  const label = asset.date + (asset.reason ? '  ' + asset.reason : '');
  return '<figure data-id="' + asset.id + '" data-label="' + label + '" class="' +
         extraClass + '"><img loading="lazy" src="' + asset.path + '" alt="">' +
         '<figcaption><span>' + asset.date + '</span><span>' +
         (asset.reason || 'accepted') + '</span></figcaption></figure>';
}

function fill(id, assets, extraClass, emptyText) {
  const host = document.getElementById(id);
  const shown = assets.slice(0, SAMPLE_LIMIT);
  host.innerHTML = shown.length
    ? shown.map(a => tile(a, extraClass)).join('')
    : '<p class="empty">' + emptyText + '</p>';
  const counter = document.getElementById(id + '-count');
  if (counter) {
    counter.textContent = assets.length
      ? '(' + assets.length + (assets.length > shown.length
          ? ', showing ' + shown.length : '') + ')'
      : '';
  }
}

function numberFor(key, value) {
  const spec = RANGES[key];
  if (!spec) { return value; }
  const decimals = spec.step < 0.01 ? 3 : (spec.step < 1 ? 2 : 0);
  return Number(value).toFixed(decimals);
}

function tomlFor() {
  const lines = ['[filter]'];
  Object.keys(BASE_LIMITS).forEach(key => {
    const value = limits[key];
    lines.push(key + ' = ' +
      (typeof value === 'boolean' ? value : numberFor(key, value)));
  });
  return lines.join('\\n');
}

function update() {
  const accepted = [];
  const rejectedNow = [];
  const added = [];
  const dropped = [];

  ASSETS.forEach(asset => {
    const reason = rejectReason(asset, limits);
    asset.reason = reason;
    if (reason) { rejectedNow.push(asset); } else { accepted.push(asset); }
    if (reason && !asset.baseline) { dropped.push(asset); }
    if (!reason && asset.baseline) { added.push(asset); }
  });

  document.getElementById('summary').innerHTML =
    '<span>accepted <b>' + accepted.length + '</b> of ' + ASSETS.length + '</span>' +
    '<span class="delta-add">+' + added.length + ' would be added</span>' +
    '<span class="delta-drop">\\u2212' + dropped.length + ' would be dropped</span>';

  fill('added', added, 'added',
       'Nothing new passes yet — loosen a threshold above.');
  fill('removed', dropped, 'removed',
       'Nothing currently accepted would be lost.');

  const groups = {};
  rejectedNow.forEach(a => { (groups[a.reason] = groups[a.reason] || []).push(a); });
  const host = document.getElementById('reject-groups');
  host.innerHTML = Object.keys(groups).sort(
      (a, b) => groups[b].length - groups[a].length).map(reason => {
    const list = groups[reason].slice(0, SAMPLE_LIMIT);
    const extra = groups[reason].length > list.length
      ? ' \\u2014 showing ' + list.length + ' of ' + groups[reason].length : '';
    return '<h2>' + reason + ' <span>(' + groups[reason].length + extra + ')</span></h2>' +
           '<div class="grid">' + list.map(a => tile(a, '')).join('') + '</div>';
  }).join('') || '<p class="empty">Nothing is being rejected.</p>';

  document.getElementById('toml').value = tomlFor();
  syncRejected();
}

document.querySelectorAll('.slider input').forEach(input => {
  const key = input.dataset.limit;
  const row = input.closest('.slider');
  const out = row.querySelector('output');

  function apply() {
    limits[key] = input.type === 'checkbox' ? input.checked : Number(input.value);
    if (out) { out.textContent = input.type === 'checkbox' ? '' : numberFor(key, limits[key]); }
    row.classList.toggle('changed', limits[key] !== BASE_LIMITS[key]);
    update();
  }

  input.addEventListener('input', apply);
  const reset = row.querySelector('button');
  if (reset) {
    reset.addEventListener('click', () => {
      if (input.type === 'checkbox') { input.checked = BASE_LIMITS[key]; }
      else { input.value = BASE_LIMITS[key]; }
      apply();
    });
  }
});

// -- explaining one photo in the viewer ----------------------------------- //

const assetById = new Map(ASSETS.map(a => [a.id, a]));

// At least one decimal more than the slider shows, so a value just past its
// limit does not print as equal to it.
function valueFor(key, value) {
  if (value === null || value === undefined) { return '\u2014'; }
  const spec = RANGES[key];
  const decimals = !spec || spec.step === undefined || spec.step < 1 ? 3 : 1;
  return Number(value).toFixed(decimals);
}

function passesWhen(row) {
  const t = numberFor(row.limit, row.threshold);
  if (row.op === 'flag') { return row.threshold ? 'allowed' : 'not allowed'; }
  if (row.op === 'abs_gt') { return '|x| \u2264 ' + t; }
  if (row.op === 'gt') { return '\u2264 ' + t; }
  if (row.op === 'lt') { return '\u2265 ' + t; }
  if (row.op === 'max_gt') { return 'each \u2264 ' + t; }
  return t;
}

function shownValue(row) {
  if (row.op === 'flag') { return row.values[0] ? 'yes' : 'no'; }
  return row.values.map(v => valueFor(row.limit, v)).join(' / ');
}

function describeAsset(id) {
  const asset = assetById.get(id);
  if (!asset) { return null; }
  const box = document.createElement('div');
  const title = document.createElement('h3');
  const note = document.createElement('p');
  box.appendChild(title);
  box.appendChild(note);

  if (!asset.detected) {
    title.textContent = 'no_face_detected';
    note.textContent = 'No face was found, so there is nothing to measure. ' +
                       'No threshold can bring this photo back.';
    return box;
  }

  const rows = breakdown(asset, limits);
  const failing = rows.filter(r => r.failed);
  title.textContent = failing.length ? 'Rejected: ' + failing[0].reason
                                     : 'Accepted at these thresholds';
  note.textContent = failing.length > 1
    ? 'Fails ' + failing.length + ' checks. It is filed under the first; ' +
      'every red row has to be relaxed to keep it.'
    : failing.length ? 'Fails one check, shown in red.'
    : 'Passes every check at the current slider positions.';

  // Failures first: they are the answer to "which slider", and on a phone the
  // rest of the table is below the fold.
  const table = document.createElement('table');
  failing.concat(rows.filter(r => !r.failed)).forEach(row => {
    const tr = document.createElement('tr');
    if (row.failed) { tr.className = 'fail'; }
    else if (!row.measured && row.op !== 'flag') { tr.className = 'skip'; }

    const name = document.createElement('td');
    name.textContent = row.label;
    const why = document.createElement('span');
    why.className = 'why';
    why.textContent = row.reason + (row.decides ? '  \u00b7 filed here' : '');
    name.appendChild(why);

    const value = document.createElement('td');
    value.className = 'num';
    value.textContent = shownValue(row);
    const limit = document.createElement('td');
    limit.className = 'num';
    limit.textContent = passesWhen(row);

    tr.appendChild(name);
    tr.appendChild(value);
    tr.appendChild(limit);
    table.appendChild(tr);
  });
  box.appendChild(table);
  return box;
}

describe = describeAsset;

ASSETS.forEach(a => { a.baseline = Boolean(rejectReason(a, limits)); });
update();
"""

def _viewer_html(curate: bool) -> str:
    """The full-size viewer. `curate` is the contact sheet: only there can a
    photo be rejected or its bucket compared, so only there does the viewer
    offer the keys for it."""
    flag = ' data-curate="true"' if curate else ""
    return (f'<div id="viewer"{flag} hidden><div class="stage">'
            '<img id="viewer-img" alt=""><div id="viewer-details" hidden></div></div>'
            '<div class="meta" id="viewer-meta"></div></div>'
            '<div id="compare" hidden></div>')

_TILE_SIZES = {"S": "220px", "M": "340px", "L": "520px"}


def _size_controls(active: str = "M") -> str:
    """The tile-size buttons, with `active` pressed.

    Which button is pressed and what the grid actually renders at have to agree,
    so both are derived from `_TILE_SIZES` and the page sets the variable from
    the same name -- a sheet claiming S while drawing at M is simply wrong, and
    nothing on screen would say which of the two to believe.
    """
    buttons = "".join(
        f'<button data-tile="{px}"'
        + (' aria-pressed="true"' if name == active else "")
        + f">{name}</button>"
        for name, px in _TILE_SIZES.items()
    )
    return f'<span class="count">size</span>{buttons}'


def _screen_controls(spares: int, screen_page: str) -> str:
    """Buttons for spreading a comparison over one to n screens, or nothing.

    Offered only as far as there are runner-ups to fill them: with eight, a
    third screen could only ever say "nothing more", so it is not a choice worth
    showing -- and with four, one screen holds them all and there is no choice.
    The page presses the right button itself: the count is whichever extra
    windows are open, and they announce themselves to it.
    """
    most = min(MAX_SCREENS, math.ceil(spares / PER_SCREEN))
    if most < 2:
        return ""
    buttons = "".join(
        f'<button data-screens="{n}"' + (' aria-pressed="true"' if n == 1 else "")
        + f">{n}</button>"
        for n in range(1, most + 1)
    )
    return (f'<span class="count">screens</span>{buttons}'
            f'<span class="count" id="screens-note" '
            f'data-page="{html.escape(screen_page)}"></span>')


def _page(title: str, lede: str, body: str, script: str = "",
          tile: str = "M") -> str:
    # The starting size rides on <html> rather than waiting for the script, so
    # the grid paints at the right size instead of flashing through another.
    # <html> specifically, because that is `documentElement`: the size buttons
    # set the variable there, and an inline style on <body> would outrank them
    # for everything inside it and quietly stop the buttons working.
    style = f' style="--tile:{_TILE_SIZES[tile]}"'
    return (
        f"<!doctype html>\n<html lang=\"en\"{style}>\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        f"<title>{html.escape(title)}</title>\n<style>{_CSS}</style>\n</head>\n"
        "<body>\n"
        f"<h1>{html.escape(title)}</h1>\n<p class=\"lede\">{html.escape(lede)}</p>\n"
        f"{body}\n"
        + (f"<script>{script}</script>\n" if script else "")
        + "</body>\n</html>\n"
    )


def _screen_page() -> str:
    """The page an extra monitor shows. It carries the sheet's stylesheet, so a
    runner-up is drawn the same on every screen, and nothing else of it."""
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<title>grow-up — screen</title>\n"
        f"<style>{_CSS}</style>\n</head>\n<body>\n"
        '<div id="compare"><div class="head"><span>Waiting for the contact sheet.'
        "</span></div></div>\n"
        f"<script>{_DRAW_JS}{_SCREEN_JS}</script>\n"
        "</body>\n</html>\n"
    )


def _rel(path: str | Path, start: Path) -> str:
    return html.escape(os.path.relpath(str(path), start).replace(os.sep, "/"))


def _card(asset_id: str, path: str, when: str, label: str, base: Path,
          rejected: bool = False) -> str:
    state = ' class="rejected"' if rejected else ""
    action = "keep" if rejected else "reject"
    return (
        f'<figure{state} data-id="{html.escape(asset_id)}" '
        f'data-label="{html.escape(label)}">'
        f'<img loading="lazy" src="{_rel(path, base)}" alt="">'
        f'<figcaption><span>{html.escape(when)}</span>'
        f'<button type="button" class="reject">{action}</button>'
        f'<span>{html.escape(label.split()[-1])}</span></figcaption></figure>'
    )


def _bucket_card(bucket: str, candidates: list[dict]) -> str:
    """One bucket: its current pick, with the runner-ups beneath it.

    Everything mutable is left to the page. The server renders the top candidate
    so the sheet is meaningful before any interaction, and the JS repaints from
    the same list as rejections come and go.
    """
    top = candidates[0]
    label = f"{top['date']}  #{top['seq']}"
    # One screen's worth as thumbnails; the rest are counted and a click away in
    # compare, which draws them all. Every one is still in the bucket listing,
    # so promotion reaches the hidden ones exactly as it does these.
    spares = "".join(
        f'<button type="button" class="alt" data-alt="{html.escape(spare["id"])}" '
        f'title="{html.escape(spare["date"])}">'
        f'<img loading="lazy" src="{spare["src"]}" alt="">'
        f'</button>'
        for spare in candidates[1:1 + PER_SCREEN]
    )
    unshown = len(candidates) - 1 - PER_SCREEN
    if unshown > 0:
        spares += (f'<button type="button" class="compare-open more">'
                   f'+{unshown} more</button>')
    tray = f'<div class="alts" data-count="{len(candidates) - 1}">{spares}</div>' if spares else ""
    return (
        f'<figure data-bucket="{html.escape(bucket)}" '
        f'data-id="{html.escape(top["id"])}" '
        f'data-label="{html.escape(label)}">'
        f'<img loading="lazy" src="{top["src"]}" alt="">'
        f'<figcaption><span class="when">{html.escape(top["date"])}</span>'
        + ('<button type="button" class="compare-open">compare</button>'
           if spares else "")
        + '<button type="button" class="pin">pin</button>'
        '<button type="button" class="reject">reject</button>'
        f'<span class="rank"></span></figcaption>'
        f"{tray}</figure>"
    )


def write_contact_sheet(conn: sqlite3.Connection, out_path: Path,
                        manual: frozenset[str] | set[str] = frozenset(),
                        pinned: Sequence[str] = ()) -> int:
    """Accepted frames in date order, click to toggle rejection.

    Anything already in rejects.json is seeded into the page, and what was
    rejected is shown in its own strip below. Without that, `select` dropping
    those photos would leave them with no card, and the next download -- which
    replaces the whole file -- would quietly un-reject every one of them. The
    pins are seeded whole for the same reason, on a card or not.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base = out_path.parent
    rows = conn.execute(
        "SELECT f.asset_id, f.path, f.seq, a.local_datetime, s.bucket, s.rank,"
        "       s.alternate, s.bucket_size,"
        # By score alone, for the page to fall back to when a pin is taken off.
        # Without pins the two ranks are one, which also covers a selection from
        # before pins existed; a photo the filters reject has only its pin.
        "       CASE WHEN m.reject_reason IS NULL"
        "            THEN coalesce(s.unpinned_rank, s.rank) END AS unpinned_rank"
        "  FROM frames f"
        "  JOIN assets a ON a.id = f.asset_id"
        "  JOIN selection s ON s.asset_id = f.asset_id"
        "  LEFT JOIN metrics m ON m.asset_id = f.asset_id"
        " ORDER BY f.seq ASC"
    ).fetchall()

    # One entry per bucket, its candidates best first. The page walks this list
    # when you reject, so the grid always shows the video as it would be -- which
    # is the whole point: judging a replacement used to cost a full re-run.
    order: list[str] = []
    buckets: dict[str, list[dict]] = {}
    sizes: dict[str, int | None] = {}
    for row in sorted(rows, key=lambda r: (r["bucket"], r["rank"])):
        if row["bucket"] not in buckets:
            buckets[row["bucket"]] = []
            order.append(row["bucket"])
            sizes[row["bucket"]] = row["bucket_size"]
        buckets[row["bucket"]].append({
            "id": row["asset_id"],
            "src": _rel(row["path"], base),
            "date": (row["local_datetime"] or "")[:10],
            "seq": row["seq"],
            "rank": row["rank"],
            "unpinned": row["unpinned_rank"],
        })
    order.sort(key=lambda b: buckets[b][0]["seq"])

    cards = [_bucket_card(bucket, buckets[bucket]) for bucket in order]
    picks = [c[0] for c in buckets.values()]

    # No warped frame exists for a rejected photo -- select excluded it, so align
    # never touched it -- so these show the cached original instead.
    dropped = conn.execute(
        "SELECT a.id AS asset_id, d.path, a.local_datetime FROM assets a"
        "  JOIN downloads d ON d.asset_id = a.id"
        " ORDER BY a.local_datetime ASC"
    ).fetchall()
    dropped = [r for r in dropped if r["asset_id"] in manual]
    rejected_cards = [
        _card(row["asset_id"], row["path"], (row["local_datetime"] or "")[:10],
              f"{(row['local_datetime'] or '')[:10]}  dropped", base, rejected=True)
        for row in dropped
    ]

    # `more` is how many photos in the bucket passed the filters and are not
    # on this page. Reject every candidate here and `select` still has those to
    # promote, so the card must not call the bucket empty -- that is exactly
    # when the next encode puts in a photo nobody has looked at. None when the
    # selection predates the count: unknown, which the page says rather than
    # guessing either way.
    def more(bucket: str) -> int | None:
        size = sizes[bucket]
        return None if size is None else max(0, size - len(buckets[bucket]))

    listing = [{"bucket": b, "candidates": buckets[b], "more": more(b)} for b in order]
    seed = (f'<script type="application/json" id="rejected-seed">'
            f'{json.dumps(sorted(manual))}</script>\n'
            f'<script type="application/json" id="pinned-seed">'
            f'{json.dumps(list(pinned))}</script>\n'
            f'<script type="application/json" id="buckets">'
            f'{json.dumps(listing)}</script>\n')
    aside = ""
    if rejected_cards:
        aside = (
            '<h2 class="dropped">Rejected by hand</h2>\n'
            '<p class="note">Their buckets fell through to the next best photo. '
            'Click one to keep it again, download rejects.json, then re-run '
            '<code>grow-up select &amp;&amp; grow-up align &amp;&amp; grow-up encode</code> '
            'and reload this page.</p>\n'
            f'<div class="grid">{"".join(rejected_cards)}</div>\n'
        )

    # Extra screens only pay off past one screen's worth of runner-ups, and
    # their page is written only then. Removed otherwise: left behind by an
    # earlier sheet, it would be a page that nothing here can talk to.
    screen_page = out_path.with_name(f"{out_path.stem}-screen.html")
    most_spares = max((len(c) - 1 for c in buckets.values()), default=0)
    screen_controls = _screen_controls(most_spares, screen_page.name)
    if screen_controls:
        screen_page.write_text(_screen_page(), encoding="utf-8")
    else:
        screen_page.unlink(missing_ok=True)

    body = (
        seed +
        '<div class="bar">'
        '<button id="save">Download rejects.json</button>'
        '<button id="clear">Clear rejections</button>'
        '<span class="count"><b id="n">0</b> rejected, <b id="pins">0</b> pinned</span>'
        '<span class="spacer"></span>'
        f"{screen_controls}"
        f'{_size_controls("S")}'
        "</div>\n"
        '<p class="notice" id="more-note" hidden></p>\n'
        f'<div class="grid">{"".join(cards)}</div>\n'
        f"{aside}"
        '<textarea id="out" readonly></textarea>\n'
        f"{_viewer_html(curate=True)}"
    )
    lede = (
        "Click a frame to open it full size; the arrow keys step through the sequence "
        "without moving the image, which is how alignment jitter becomes visible. Press r "
        "(or the reject button) to drop a frame, or p (or pin) to keep it first in its "
        "bucket whatever else turns up. Then download rejects.json into this "
        "directory, re-run `grow-up select && grow-up align && grow-up encode` and reload "
        "this page -- a rejected frame's bucket falls through to its next best photo "
        "rather than disappearing. Rejecting catches what landmarks cannot: sunglasses, a hand over the "
        "face, or someone else mistagged as the subject."
    )
    out_path.write_text(_page("grow-up — accepted frames", lede, body, _JS, tile="S"),
                        encoding="utf-8")
    return len(picks)


def _slider_range(values: list[float], current: float, op: str) -> dict:
    """Pick a slider range from the observed data, not from a guess.

    Thresholds only mean something relative to the spread of this library's
    photos, so the track covers what actually occurs -- with the configured
    value always reachable.
    """
    pool = [abs(v) if op == "abs_gt" else v for v in values if v is not None]
    pool.append(current)
    low, high = min(min(pool), 0.0), max(pool)
    if high <= low:
        high = low + 1.0
    span = high - low
    step = 10 ** math.floor(math.log10(span / 100)) if span > 0 else 0.01
    return {"min": round(low - 0 if low >= 0 else low, 6),
            "max": round(high + step, 6),
            "step": max(step, 1e-4)}


def _collect(conn: sqlite3.Connection, out_dir: Path) -> list[dict]:
    rows = conn.execute(
        "SELECT m.*, a.local_datetime, d.path"
        "  FROM metrics m"
        "  JOIN assets a ON a.id = m.asset_id"
        "  LEFT JOIN downloads d ON d.asset_id = m.asset_id"
        " ORDER BY a.local_datetime ASC, a.id ASC"
    ).fetchall()

    assets = []
    for row in rows:
        asset = {
            "id": row["asset_id"],
            "date": (row["local_datetime"] or "")[:10],
            "path": _rel(row["path"], out_dir) if row["path"] else "",
            # What the pipeline itself decided, used when no thresholds are
            # supplied to re-evaluate against.
            "stored_reason": row["reject_reason"],
        }
        for field in _METRIC_FIELDS:
            asset[field] = row[field] if field in row.keys() else None
        assets.append(asset)
    return assets


def write_rejects_gallery(conn: sqlite3.Connection, out_path: Path,
                          limit_per_reason: int = MAX_REJECT_SAMPLES,
                          limits: dict | None = None,
                          manual: frozenset[str] | set[str] = frozenset(),
                          pinned: Sequence[str] = ()) -> int:
    """Threshold tuner: sliders over the live filter, with a before/after diff.

    A static list of rejects shows what was dropped but not what a different
    threshold would buy, which is the actual question. Every analyzed photo's
    metrics are embedded, and the page re-runs the real rule table against them
    as the sliders move.

    Hand-rejected photos are left out entirely. The sliders are about thresholds,
    and offering to add back a photo you deliberately dropped would be noise --
    worse, it would read as the tuner disagreeing with the pipeline. Pinned
    photos are left out for the same reason: no slider can add or drop them.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    limits = dict(limits or {})
    decided = {*manual, *pinned}
    assets = [a for a in _collect(conn, out_path.parent) if a["id"] not in decided]

    # Server-render the initial grouping so the page is meaningful before any
    # interaction, and identical to what the pipeline just did.
    groups: dict[str, list[dict]] = {}
    for asset in assets:
        if limits:
            reason = hard_reject(
                FaceMetrics(**{k: v for k, v in asset.items()
                               if k in FaceMetrics.__dataclass_fields__}),
                limits,
            )
        else:
            reason = asset["stored_reason"]
        asset["reason"] = reason
        if reason:
            groups.setdefault(reason, []).append(asset)

    sections = []
    total = 0
    for reason in sorted(groups, key=lambda r: -len(groups[r])):
        sample = [a for a in groups[reason] if a["path"]][:limit_per_reason]
        total += len(sample)
        extra = (f" — showing {len(sample)} of {len(groups[reason])}"
                 if len(groups[reason]) > len(sample) else "")
        cards = "".join(
            f'<figure data-id="{html.escape(a["id"])}" '
            f'data-label="{html.escape(a["date"] + "  " + reason)}">'
            f'<img loading="lazy" src="{a["path"]}" alt="">'
            f'<figcaption><span>{html.escape(a["date"])}</span>'
            f'<span>{html.escape(reason)}</span></figcaption></figure>'
            for a in sample
        )
        sections.append(f"<h2>{html.escape(reason)} "
                        f"<span>({len(groups[reason])}{html.escape(extra)})</span></h2>"
                        f'<div class="grid">{cards}</div>')

    ranges: dict[str, dict] = {}
    rows_html = []
    for rule in RULES:
        if rule.limit in ranges or rule.limit not in limits:
            continue
        # max_gaze governs both gaze checks. Labelling its slider after only the
        # first, and sizing it from only gaze_x, hid that it also decides gaze
        # up/down -- and could stop short of the photos gaze_y rejected.
        sharing = [r for r in RULES if r.limit == rule.limit]
        label = ", ".join(dict.fromkeys(r.label for r in sharing))
        current = limits[rule.limit]
        if isinstance(current, bool):
            control = ('<input type="checkbox" data-limit="'
                       f'{rule.limit}"{" checked" if current else ""}>')
            ranges[rule.limit] = {}
        else:
            values = [a[f] for r in sharing for f in r.fields for a in assets]
            spec = _slider_range(values, float(current), rule.op)
            ranges[rule.limit] = spec
            control = (f'<input type="range" data-limit="{rule.limit}" '
                       f'min="{spec["min"]}" max="{spec["max"]}" '
                       f'step="{spec["step"]}" value="{current}">')
        rows_html.append(
            f'<label class="slider"><span class="name">{html.escape(label)}</span>'
            f'{control}<output></output>'
            f'<button type="button">reset</button></label>'
        )

    data = (f"const RULES={json.dumps([r.__dict__ for r in RULES])};"
            f"const BASE_LIMITS={json.dumps(limits)};"
            f"const RANGES={json.dumps(ranges)};"
            f"const SAMPLE_LIMIT={limit_per_reason};"
            f"const ASSETS={json.dumps(assets)};")

    # Without thresholds there is nothing to tune, so the page degrades to the
    # static grouping rather than rendering dead controls.
    tuner_html = (
        f'<section id="tuner"><div class="sliders">{"".join(rows_html)}</div>'
        '<div id="summary"></div>'
        '<textarea id="toml" readonly></textarea></section>\n'
        '<h2>Would be added <span id="added-count"></span></h2>'
        '<div class="grid" id="added"></div>\n'
        '<h2>Would be dropped <span id="removed-count"></span></h2>'
        '<div class="grid" id="removed"></div>\n'
    ) if limits else ""

    body = (
        f'<div class="bar">{_size_controls()}</div>\n'
        f"{tuner_html}"
        f'<div id="reject-groups">{"".join(sections)}</div>\n'
        f"{_viewer_html(curate=False)}"
    )
    if limits:
        title = "grow-up — threshold tuner"
        lede = (
            "Move a slider to see exactly which photos that threshold would add or drop — "
            "the page re-runs the same filter the pipeline uses, over every analyzed photo. "
            "When it looks right, copy the [filter] block into config.toml and re-run "
            "select; no re-analysis is needed. Click any photo to see it full size, "
            "with every check it was measured against -- the ones it fails in red, "
            "so you can tell which slider to move."
        )
        script = data + _FILTER_JS + _JS + _TUNER_JS
    else:
        title = "grow-up — rejected frames"
        lede = (
            "A sample of what was filtered out, grouped by reason. Read this before trusting "
            "the acceptances: if good frames appear here, the corresponding threshold in "
            "config.toml is too tight. Click any photo to see it full size."
        )
        script = _JS

    out_path.write_text(_page(title, lede, body, script), encoding="utf-8")
    return total


@dataclass(frozen=True)
class Choices:
    """What somebody decided by hand, photo by photo: the contents of rejects.json.

    One file for both, though its name fits only the first. The sheet saves by
    downloading, and two downloads to put in place would sooner or later be one.
    """

    rejected: frozenset[str] = frozenset()
    pinned: tuple[str, ...] = ()       # oldest first: a later pin leads its bucket

    def with_pin(self, asset_id: str) -> Choices:
        """Pinned last, and so first in its bucket. A pin takes a rejection back."""
        return Choices(self.rejected - {asset_id},
                       (*self.without_pin(asset_id).pinned, asset_id))

    def without_pin(self, asset_id: str) -> Choices:
        return Choices(self.rejected, tuple(p for p in self.pinned if p != asset_id))


def load_choices(path: Path) -> Choices:
    """Read rejects.json. Absent file means nothing was decided."""
    if not path.exists():
        return Choices()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        data = {"rejected": data}
    rejected = frozenset(str(x) for x in data.get("rejected", []))
    # Neither the page nor `grow-up pin` writes a photo down as both, so only an
    # edit by hand can. Settled here, once: `encode` leaves out what is rejected
    # without asking about pins, and `select` must not promise it the bucket.
    pinned = dict.fromkeys(str(x) for x in data.get("pinned", []))
    return Choices(rejected, tuple(p for p in pinned if p not in rejected))


def save_choices(path: Path, choices: Choices) -> None:
    """Write rejects.json, whole or not at all: nothing can regenerate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps({"rejected": sorted(choices.rejected),
                                   "pinned": list(choices.pinned)}, indent=2),
                       encoding="utf-8")
    partial.replace(path)


def load_manual_rejects(path: Path) -> set[str]:
    """Only the rejections in rejects.json."""
    return set(load_choices(path).rejected)
