"use strict";

// Turns one rally's list of touches into a sequence of ball movements on a top-down court.
// The data says who touched the ball and what they did, not where they stood, so every
// touch is drawn at a typical spot for that kind of touch. Codes match src/vbpredict/plays.py.

(function (root) {
  const SERVE = 0, RECEPTION = 1, SET = 2, ATTACK = 3, DIG = 4, BLOCK = 5;
  const KILL = 6, ACE = 7, SERVE_ERROR = 8, ATTACK_ERROR = 9, SET_ERROR = 10, BLOCK_ERROR = 11,
    HANDLING_ERROR = 12, DIG_ERROR = 13, RECEPTION_ERROR = 14, BLOCK_POINT = 15, OTHER_POINT = 16;
  const ERRORS = new Set([SERVE_ERROR, ATTACK_ERROR, SET_ERROR, BLOCK_ERROR, HANDLING_ERROR, DIG_ERROR, RECEPTION_ERROR]);

  // The court, in SVG units. The net is the vertical line in the middle; side 0 (team A) is on the left.
  const GEOM = { width: 960, height: 520, netX: 480, half: 410, top: 60, size: 410 };

  // A spot is {side, depth, lat}: depth counts from the net (0) to the end line (410); lat runs along the net.
  function xy(spot) {
    const x = spot.side === 0 ? GEOM.netX - spot.depth : GEOM.netX + spot.depth;
    return { x, y: GEOM.top + spot.lat };
  }
  const lane = (p, lanes) => lanes[((p % lanes.length) + lanes.length) % lanes.length];
  const spots = {
    serve: (side, p) => ({ side, depth: 438, lat: lane(p, [330, 205, 80]) }),
    reception: (side, p) => ({ side, depth: 255, lat: lane(p, [75, 205, 335]) }),
    set: (side) => ({ side, depth: 50, lat: 290 }),
    attack: (side, p) => ({ side, depth: 75, lat: lane(p, [45, 205, 365]) }),
    dig: (side, p) => ({ side, depth: 290, lat: lane(p, [60, 205, 350]) }),
    block: (side, p) => ({ side, depth: 14, lat: lane(p, [70, 205, 340]) }),
  };
  // Where a ball lands when it hits the floor, spread out so repeated points are not stacked.
  const floor = (side, k) => ({ side, depth: 90 + ((k * 53) % 230), lat: 40 + ((k * 97) % 330) });
  const intoNet = (side, from) => ({ side, depth: 0, lat: from.lat });
  const outOfBounds = (side, from) => ({ side, depth: 440, lat: Math.max(20, Math.min(390, from.lat + 60)) });

  const last = (name) => {
    if (!name) return "";
    return name.split(",").map((n) => n.trim().split(" ").slice(-1)[0]).join(" and ");
  };

  function spotFor(code, side, p) {
    if (code === SERVE) return spots.serve(side, p);
    if (code === RECEPTION) return spots.reception(side, p);
    if (code === SET) return spots.set(side, p);
    if (code === ATTACK) return spots.attack(side, p);
    if (code === DIG) return spots.dig(side, p);
    return spots.block(side, p);
  }

  const POINT_TEXT = {
    [KILL]: (n) => `Kill: ${n} puts the ball on the floor`,
    [ACE]: (n) => `Ace: ${n}'s serve cannot be returned`,
    [SERVE_ERROR]: (n) => `Service error: ${n}'s serve misses`,
    [ATTACK_ERROR]: (n) => `Hitting error: ${n}'s attack goes wrong`,
    [SET_ERROR]: (n) => `Setting error by ${n}`,
    [BLOCK_ERROR]: (n) => `Blocking error by ${n}`,
    [HANDLING_ERROR]: (n) => `Ball-handling error by ${n} (a double touch or a lift)`,
    [DIG_ERROR]: (n) => `Dig error by ${n}`,
    [RECEPTION_ERROR]: (n) => `Reception error by ${n}`,
    [BLOCK_POINT]: (n) => `Block: ${n} stops the attack for a point`,
    [OTHER_POINT]: () => "The rally ends",
  };
  const TOUCH_TEXT = {
    [SERVE]: (n, t) => `${t} serves (${n})`,
    [RECEPTION]: (n, t) => `${t} receives the serve (${n})`,
    [SET]: (n) => `${n} sets the ball`,
    [ATTACK]: (n) => `${n} attacks`,
    [DIG]: (n) => `${n} digs the ball up`,
    [BLOCK]: (n) => `${n} blocks at the net`,
  };

  /**
   * touches: [[side, code, playerIndex], ...]; players: names; teams: [nameA, nameB]; seed: a small integer
   * that varies where balls land. Returns {beats, scorer, summary}.
   * Each beat: {to: spot, text, side, name, marker: bool, kind: "touch" | "land" | "net" | "out", code}
   */
  function beatsFor(touches, players, teams, seed) {
    const beats = [];
    let ball = null;
    const nameOf = (p) => last(players[p] || "");
    touches.forEach(([side, code, p], i) => {
      const name = nameOf(p);
      const prev = i > 0 ? touches[i - 1] : null;
      if (code <= BLOCK) {
        const to = spotFor(code, side, p);
        beats.push({ to, from: ball, text: TOUCH_TEXT[code](name, teams[side]), side, name, marker: true, kind: "touch", code, player: p });
        ball = to;
        return;
      }
      // the rally ends here
      const text = POINT_TEXT[code](name);
      const scorer = ERRORS.has(code) ? 1 - side : side;
      let to, kind;
      if (code === KILL || code === ACE || code === OTHER_POINT || code === BLOCK_POINT) {
        to = floor(1 - scorer, seed + i); kind = "land";
        if (code === BLOCK_POINT) to = { ...to, depth: 30 + (to.depth % 90) };
      } else if (code === SERVE_ERROR || code === ATTACK_ERROR) {
        const net = (seed + i) % 2 === 0;
        to = net ? intoNet(side, ball || spots.serve(side, p)) : outOfBounds(1 - side, ball || spots.serve(side, p));
        kind = net ? "net" : "out";
      } else {
        to = floor(side, seed + i); kind = "land";
      }
      beats.push({ to, from: ball, text, side: scorer, name, marker: false, kind, code, point: true, scorer, player: p });
      ball = to;
    });
    const end = beats[beats.length - 1];
    return { beats, scorer: end ? end.scorer : null, summary: end ? end.text : "" };
  }

  const api = { beatsFor, xy, GEOM, last,
    codes: { SERVE, RECEPTION, SET, ATTACK, DIG, BLOCK, KILL, ACE, SERVE_ERROR, ATTACK_ERROR, SET_ERROR, BLOCK_ERROR, HANDLING_ERROR, DIG_ERROR, RECEPTION_ERROR, BLOCK_POINT, OTHER_POINT } };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Court = api;
})(typeof self !== "undefined" ? self : this);
