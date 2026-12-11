/* XiaoZhiFace — hand-drawn cute face renderer for the device simulator.
 *
 * No image assets: every frame is drawn with Canvas 2D from a small parameter set,
 * so expressions morph continuously instead of swapping pictures.
 *
 *   const face = XiaoZhiFace.create(canvas);
 *   face.setEmotion("happy");        // morphs over ~0.4 s
 *   face.setMode("speaking");        // idle | listening | speaking
 *   face.setLevel(0.6);              // 0..1 audio level (mouth while speaking, halo while listening)
 *   XiaoZhiFace.renderStatic(canvas, "laughing");   // one-frame thumbnail
 */
(function () {
  "use strict";

  var TAU = Math.PI * 2;
  var INK = "#d1f6df";
  var MOUTH = "#a3daca";
  var MOUTH_IN = "#80a99f";
  var TONGUE = "#e3ad9f";
  var PAL = {
    base: { light: "#f3f8e7", edge: "#bdddcf", line: "#8cbeb1" },
    cool: { light: "#F4F8FF", edge: "#D5E3F7", line: "#8FA9CF" },
    warm: { light: "#fff3df", edge: "#ead1ae", line: "#dcb18d" }
  };
  var TRANSITION_S = 0.42;
  var NUM_KEYS = ["hue", "curve", "open", "width", "eyeOpen", "eyeScaleL", "eyeScaleR", "lookX", "lookY",
                 "cross", "pupil", "browY", "browTilt", "browL", "browR", "blush", "tilt", "bob",
                 "scale", "shake", "x"];
  var STYLE_KEYS = ["mouth", "eyeL", "eyeR"];
  var EXTRAS = ["tear", "hearts", "sparkle", "sweat", "zzz", "dots", "question", "anger"];

  function lerp(a, b, k) { return a + (b - a) * k; }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function ease(k) { return k * k * (3 - 2 * k); }

  function hexToRgb(h) {
    var n = parseInt(h.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function mixHex(a, b, k) {
    var x = hexToRgb(a), y = hexToRgb(b);
    return "rgb(" + Math.round(lerp(x[0], y[0], k)) + "," + Math.round(lerp(x[1], y[1], k)) + "," +
           Math.round(lerp(x[2], y[2], k)) + ")";
  }
  function palette(hue) {
    var from = PAL.base, to = hue >= 0 ? PAL.warm : PAL.cool, k = clamp(Math.abs(hue), 0, 1);
    return { light: mixHex(from.light, to.light, k), edge: mixHex(from.edge, to.edge, k), line: mixHex(from.line, to.line, k) };
  }

  // ── emotion targets ────────────────────────────────────────────────────────
  var BASE = {
    hue: 0, curve: 0.35, open: 0, width: 1, mouth: "smile",
    eyeOpen: 1, eyeL: "round", eyeR: "round", eyeScaleL: 1, eyeScaleR: 1,
    lookX: 0, lookY: 0, cross: 0, pupil: 1,
    browY: 0, browTilt: 0, browL: 1, browR: 1,
    blush: 0.25, tilt: 0, bob: 0, scale: 1, shake: 0,
    x: 1, extras: []
  };

  var E = {
    neutral:     {},
    happy:       { curve: 0.85, width: 1.1, eyeOpen: 0.94, blush: 0.45, bob: 1 },
    laughing:    { curve: 1, open: 0.72, width: 1.25, mouth: "open", eyeL: "arc", eyeR: "arc", blush: 0.55, shake: 1, extras: ["sparkle"] },
    funny:       { curve: 0.7, width: 1.05, mouth: "tongue", eyeL: "arc", eyeR: "round", blush: 0.4, tilt: 0.12 },
    sad:         { curve: -0.55, width: 0.9, eyeOpen: 0.8, browTilt: -1, browY: -2, lookY: 0.45, blush: 0.1, tilt: -0.06, hue: -0.35, extras: ["tear"] },
    angry:       { curve: -0.45, width: 0.85, mouth: "flat", eyeOpen: 0.86, pupil: 0.75, browTilt: 1, browY: 6, blush: 0.15, hue: 0.6, extras: ["anger"] },
    crying:      { curve: -0.7, open: 0.3, width: 1.0, mouth: "wavy", eyeL: "closed", eyeR: "closed", browTilt: -1, blush: 0.35, hue: -0.3, shake: 0.35, x: 2, extras: ["tear"] },
    loving:      { curve: 0.8, mouth: "smile", eyeL: "heart", eyeR: "heart", blush: 0.9, bob: 0.6, extras: ["hearts"] },
    embarrassed: { curve: 0.1, width: 0.8, mouth: "wavy", eyeOpen: 0.82, lookX: 0.7, lookY: 0.2, blush: 1, tilt: 0.08, extras: ["sweat"] },
    surprised:   { curve: 0, open: 0.45, width: 0.6, mouth: "o", eyeOpen: 1.25, pupil: 0.7, browY: -8, blush: 0.2, scale: 1.06 },
    shocked:     { curve: -0.1, open: 0.7, width: 0.75, mouth: "o", eyeOpen: 1.3, pupil: 0.55, browY: -10, blush: 0, hue: -0.5, shake: 0.6, extras: ["sweat"] },
    thinking:    { curve: 0.05, width: 0.55, mouth: "flat", eyeOpen: 0.9, lookX: -0.5, lookY: -0.7, browL: 1, browR: 0.4, tilt: -0.1, extras: ["dots"] },
    winking:     { curve: 0.75, width: 1.05, mouth: "smile", eyeL: "arc", eyeR: "round", blush: 0.45, tilt: 0.08, extras: ["sparkle"] },
    cool:        { curve: 0.55, width: 0.95, mouth: "smirk", eyeL: "shade", eyeR: "shade", blush: 0.15, tilt: -0.05 },
    relaxed:     { curve: 0.5, width: 0.9, mouth: "smile", eyeL: "closed", eyeR: "closed", blush: 0.4, bob: 0.5 },
    delicious:   { curve: 0.7, open: 0.25, mouth: "tongue", eyeL: "arc", eyeR: "arc", blush: 0.5, extras: ["sparkle"] },
    kissy:       { curve: 0.3, width: 0.5, mouth: "kiss", eyeL: "arc", eyeR: "round", blush: 0.7, tilt: 0.1, extras: ["hearts"] },
    confident:   { curve: 0.6, mouth: "smirk", eyeOpen: 0.9, browL: 0.3, browR: 1.2, browY: -2, blush: 0.25, tilt: -0.07, extras: ["sparkle"] },
    sleepy:      { curve: 0.05, width: 0.7, mouth: "flat", eyeOpen: 0.38, browY: 4, blush: 0.3, tilt: 0.1, bob: 0.4, hue: -0.15, extras: ["zzz"] },
    silly:       { curve: 0.8, width: 1.1, mouth: "tongue", eyeOpen: 1.05, cross: 1, browY: -4, blush: 0.45, tilt: 0.14 },
    confused:    { curve: -0.15, width: 0.7, mouth: "wavy", eyeOpen: 0.95, eyeScaleL: 1.15, eyeScaleR: 0.85, browL: 1.3, browR: 0.4, lookX: 0.3, blush: 0.2, tilt: 0.12, extras: ["question"] }
  };

  function targetFor(name) {
    var t = {};
    var k;
    for (k in BASE) t[k] = BASE[k];
    var src = E[name] || E.neutral;
    for (k in src) t[k] = src[k];
    t.extras = (src.extras || []).slice();
    return t;
  }

  // ── small shapes ───────────────────────────────────────────────────────────
  function heart(c, x, y, s, color) {
    c.save();
    c.translate(x, y);
    c.scale(s, s);
    c.beginPath();
    c.moveTo(0, 0.42);
    c.bezierCurveTo(-0.95, -0.28, -0.45, -0.98, 0, -0.4);
    c.bezierCurveTo(0.45, -0.98, 0.95, -0.28, 0, 0.42);
    c.closePath();
    c.fillStyle = color;
    c.fill();
    c.restore();
  }

  function sparkle(c, x, y, r, a, color) {
    if (a <= 0.01) return;
    c.save();
    c.translate(x, y);
    c.globalAlpha = a;
    c.beginPath();
    for (var i = 0; i < 8; i++) {
      var ang = (i / 8) * TAU - Math.PI / 2;
      var rad = i % 2 === 0 ? r : r * 0.3;
      var px = Math.cos(ang) * rad, py = Math.sin(ang) * rad;
      if (i === 0) c.moveTo(px, py); else c.lineTo(px, py);
    }
    c.closePath();
    c.fillStyle = color || "#FFF1A8";
    c.fill();
    c.restore();
  }

  function drop(c, x, y, s, color) {
    c.save();
    c.translate(x, y);
    c.scale(s, s);
    c.beginPath();
    c.moveTo(0, -1);
    c.bezierCurveTo(0.55, -0.2, 0.62, 0.55, 0, 0.62);
    c.bezierCurveTo(-0.62, 0.55, -0.55, -0.2, 0, -1);
    c.closePath();
    c.fillStyle = color;
    c.fill();
    c.restore();
  }

  function roundRect(c, x, y, w, h, r) {
    c.beginPath();
    c.moveTo(x + r, y);
    c.arcTo(x + w, y, x + w, y + h, r);
    c.arcTo(x + w, y + h, x, y + h, r);
    c.arcTo(x, y + h, x, y, r);
    c.arcTo(x, y, x + w, y, r);
    c.closePath();
  }

  // ── face parts ─────────────────────────────────────────────────────────────
  function drawSprout(c, t, sway) {
    c.save();
    c.translate(0, -116);
    c.rotate(sway * 1.4 + Math.sin(t * 1.3) * 0.05);
    c.lineCap = "round";
    c.strokeStyle = "#5FA85A";
    c.lineWidth = 6;
    c.beginPath();
    c.moveTo(0, 6);
    c.quadraticCurveTo(3, -12, 0, -24);
    c.stroke();
    for (var d = -1; d <= 1; d += 2) {
      c.save();
      c.translate(0, -24);
      c.rotate(d * (0.6 + Math.sin(t * 1.9 + d) * 0.09));
      c.beginPath();
      c.moveTo(0, 0);
      c.bezierCurveTo(d * 10, -22, d * 34, -22, d * 40, -4);
      c.bezierCurveTo(d * 28, 7, d * 10, 7, 0, 0);
      c.fillStyle = "#8FD67F";
      c.fill();
      c.lineWidth = 3.5;
      c.strokeStyle = "#5FA85A";
      c.stroke();
      c.restore();
    }
    c.restore();
  }

  function drawEye(c, x, y, style, open, lookX, lookY, pupil, scale, t) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    c.lineCap = "round";
    if (style === "arc") {
      c.beginPath();
      c.lineWidth = 7;
      c.strokeStyle = INK;
      c.arc(0, 9, 21, Math.PI * 1.12, Math.PI * 1.88);
      c.stroke();
    } else if (style === "closed") {
      c.beginPath();
      c.lineWidth = 7;
      c.strokeStyle = INK;
      c.arc(0, -7, 21, Math.PI * 0.14, Math.PI * 0.86);
      c.stroke();
    } else if (style === "heart") {
      heart(c, 0, 2, 30 + Math.sin(t * 6) * 3, "#FF5C7A");
    } else if (style === "shade") {
      roundRect(c, -32, -24, 64, 42, 15);
      c.fillStyle = "#23262F";
      c.fill();
      c.globalAlpha = 0.32;
      c.fillStyle = "#FFFFFF";
      c.beginPath();
      c.moveTo(-20, -18); c.lineTo(-6, -18); c.lineTo(-20, 8); c.closePath();
      c.fill();
      c.globalAlpha = 1;
    } else {
      var rx = 19 * (0.88 + 0.12 * pupil);
      var ry = 25 * clamp(open, 0.07, 1.3);
      var ox = lookX * 7, oy = lookY * 6;
      c.beginPath();
      c.ellipse(ox, oy, rx, ry, 0, 0, TAU);
      c.fillStyle = INK;
      c.fill();
      if (open > 0.4) {
        c.fillStyle = "#FFFFFF";
        c.beginPath();
        c.arc(ox + 6 * pupil, oy - 8 * pupil, 6.5 * pupil, 0, TAU);
        c.fill();
        c.beginPath();
        c.arc(ox - 6 * pupil, oy + 7 * pupil, 3 * pupil, 0, TAU);
        c.fill();
      }
    }
    c.restore();
  }

  function drawMouth(c, style, curve, open, width, t, round) {
    var w = 30 * width;
    var rw, rh, cy;
    c.save();
    c.translate(0, 46);
    c.lineCap = "round";
    c.lineJoin = "round";
    c.strokeStyle = MOUTH;
    c.lineWidth = 6;
    var h, i, n, x, y;
    if (style === "o") {
      c.beginPath();
      c.ellipse(0, 8, 10 + 8 * open, 8 + 17 * open, 0, 0, TAU);
      c.fillStyle = MOUTH_IN;
      c.fill();
      c.stroke();
    } else if (style === "open") {
      h = 10 + 28 * open;
      c.beginPath();
      c.moveTo(-w, 0);
      c.quadraticCurveTo(0, 5 + curve * 7, w, 0);
      c.quadraticCurveTo(0, h * 1.9, -w, 0);
      c.closePath();
      c.fillStyle = MOUTH_IN;
      c.fill();
      c.save();
      c.clip();
      c.beginPath();
      c.ellipse(0, h * 1.08, w * 0.6, h * 0.62, 0, 0, TAU);
      c.fillStyle = TONGUE;
      c.fill();
      c.restore();
      c.stroke();
    } else if (style === "talk") {
      rw = (30 - 8 * (round || 0)) * width;
      rh = 4 + 20 * open;
      cy = 9 + rh * 0.3;
      c.beginPath();
      c.ellipse(0, cy, rw, rh, 0, 0, TAU);
      c.fillStyle = MOUTH_IN;
      c.fill();
      c.stroke();
      if (open > 0.2) {
        c.save();
        c.clip();
        c.beginPath();
        c.ellipse(0, cy + rh * 0.6, rw * 0.72, rh * 0.62, 0, 0, TAU);
        c.fillStyle = TONGUE;
        c.fill();
        c.restore();
      }
    } else if (style === "wavy") {
      c.beginPath();
      n = 24;
      for (i = 0; i <= n; i++) {
        x = -w + (2 * w * i) / n;
        y = Math.sin((i / n) * Math.PI * 3 + t * 5) * 4 + 8;
        if (i === 0) c.moveTo(x, y); else c.lineTo(x, y);
      }
      c.stroke();
    } else if (style === "cat") {
      c.beginPath();
      c.moveTo(-w * 0.85, 4);
      c.quadraticCurveTo(-w * 0.42, 18, 0, 4);
      c.quadraticCurveTo(w * 0.42, 18, w * 0.85, 4);
      c.stroke();
    } else if (style === "kiss") {
      c.beginPath();
      c.moveTo(-7, 0);
      c.bezierCurveTo(9, -5, 11, 10, 0, 11);
      c.bezierCurveTo(11, 11, 9, 24, -7, 19);
      c.stroke();
    } else if (style === "flat") {
      c.beginPath();
      c.moveTo(-w * 0.7, 8);
      c.lineTo(w * 0.7, 8);
      c.stroke();
    } else if (style === "smirk") {
      c.beginPath();
      c.moveTo(-w * 0.75, 9);
      c.quadraticCurveTo(w * 0.15, 13 + curve * 9, w * 0.9, -1);
      c.stroke();
    } else if (style === "tongue") {
      c.beginPath();
      c.moveTo(-w, 2);
      c.quadraticCurveTo(0, 10 + curve * 13, w, 2);
      c.stroke();
      c.beginPath();
      c.ellipse(9, 12 + curve * 6, 11, 12 + Math.sin(t * 6) * 1.6, 0, 0, TAU);
      c.fillStyle = TONGUE;
      c.fill();
      c.stroke();
    } else {
      c.beginPath();
      c.moveTo(-w, 2);
      c.quadraticCurveTo(0, 2 + curve * 27, w, 2);
      c.stroke();
    }
    c.restore();
  }

  function drawExtras(c, p, t, extraA) {
    var a, i, ph;
    a = extraA.tear * clamp(p.x, 1, 2);
    if (a > 0.01) {
      for (i = 0; i < 2; i++) {
        ph = ((t * 0.75 + i * 0.5) % 1 + 1) % 1;
        var side = i === 0 ? -1 : 1;
        c.globalAlpha = clamp(a, 0, 1) * (1 - ph * 0.85);
        drop(c, side * 74, 18 + ph * 62, 9 + 3 * ph, "#7CC8FF");
      }
      c.globalAlpha = 1;
    }
    a = extraA.hearts;
    if (a > 0.01) {
      for (i = 0; i < 3; i++) {
        ph = ((t * 0.45 + i * 0.33) % 1 + 1) % 1;
        c.globalAlpha = clamp(a, 0, 1) * Math.sin(ph * Math.PI);
        heart(c, -70 + i * 70 + Math.sin(t * 2 + i) * 6, -80 - ph * 86, 15 + 5 * Math.sin(ph * Math.PI), "#FF6B88");
      }
      c.globalAlpha = 1;
    }
    a = extraA.sparkle;
    if (a > 0.01) {
      var pts = [[-132, -92, 13], [138, -70, 16], [-120, 62, 10], [128, 74, 12]];
      for (i = 0; i < pts.length; i++) {
        sparkle(c, pts[i][0], pts[i][1], pts[i][2] * (0.75 + 0.25 * Math.sin(t * 5 + i * 1.7)),
                clamp(a, 0, 1) * (0.55 + 0.45 * Math.sin(t * 4 + i * 2.1)), "#FFE98A");
      }
    }
    a = extraA.sweat;
    if (a > 0.01) {
      ph = ((t * 0.6) % 1 + 1) % 1;
      c.globalAlpha = clamp(a, 0, 1) * (1 - ph * 0.7);
      drop(c, 104, -70 + ph * 46, 10, "#8FD3FF");
      c.globalAlpha = 1;
    }
    a = extraA.zzz;
    if (a > 0.01) {
      c.save();
      c.fillStyle = "#B9C6E8";
      c.textAlign = "center";
      c.textBaseline = "middle";
      for (i = 0; i < 3; i++) {
        ph = ((t * 0.4 + i * 0.33) % 1 + 1) % 1;
        c.globalAlpha = clamp(a, 0, 1) * Math.sin(ph * Math.PI);
        c.font = "bold " + Math.round(20 + ph * 16) + "px sans-serif";
        c.fillText("Z", 96 + ph * 46, -96 - ph * 56);
      }
      c.restore();
    }
    a = extraA.dots;
    if (a > 0.01) {
      for (i = 0; i < 3; i++) {
        var bounce = Math.max(0, Math.sin(t * 5 - i * 0.9)) * 12;
        c.globalAlpha = clamp(a, 0, 1);
        c.fillStyle = "#F2A93B";
        c.beginPath();
        c.arc(62 + i * 28, -138 - bounce, 8, 0, TAU);
        c.fill();
      }
      c.globalAlpha = 1;
    }
    a = extraA.question;
    if (a > 0.01) {
      c.save();
      c.globalAlpha = clamp(a, 0, 1);
      c.translate(112, -108 + Math.sin(t * 3) * 6);
      c.rotate(Math.sin(t * 2.2) * 0.18);
      c.font = "bold 46px sans-serif";
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillStyle = "#F2A93B";
      c.fillText("?", 0, 0);
      c.restore();
    }
    a = extraA.anger;
    if (a > 0.01) {
      c.save();
      c.globalAlpha = clamp(a, 0, 1);
      c.translate(100, -96);
      var s = 1 + Math.sin(t * 9) * 0.12;
      c.scale(s, s);
      c.strokeStyle = "#FF5C5C";
      c.lineWidth = 6;
      c.lineCap = "round";
      for (i = 0; i < 4; i++) {
        c.save();
        c.rotate((i * Math.PI) / 2);
        c.beginPath();
        c.moveTo(6, 16);
        c.quadraticCurveTo(6, 6, 16, 6);
        c.stroke();
        c.restore();
      }
      c.restore();
    }
  }

  // ── one frame ──────────────────────────────────────────────────────────────
  function drawFrame(c, size, p, t, extraA) {
    var cx = size / 2, cy = size / 2 + 10;
    c.clearRect(0, 0, size, size);

    // ground shadow (does not follow the bob)
    c.save();
    c.globalAlpha = 0.16;
    c.fillStyle = "#000000";
    c.beginPath();
    c.ellipse(cx, cy + 142, 92, 13, 0, 0, TAU);
    c.fill();
    c.restore();

    c.save();
    c.translate(cx + p.shakeX, cy + p.bobY);
    c.rotate(p.sway);
    c.scale(p.scale * p.breathe, p.scale * (2 - p.breathe));

    // listening halo
    if (p.listening > 0.02) {
      c.save();
      c.globalAlpha = 0.12 + 0.4 * p.listening;
      c.strokeStyle = "#4F8CFF";
      c.lineWidth = 5;
      c.beginPath();
      c.ellipse(0, 0, 152 + p.listening * 10, 140 + p.listening * 10, 0, 0, TAU);
      c.stroke();
      c.restore();
    }

    drawSprout(c, t, p.sway);

    var pal = palette(p.hue);
    var g = c.createRadialGradient(-34, -54, 18, 0, 0, 150);
    g.addColorStop(0, pal.light);
    g.addColorStop(1, pal.edge);
    c.beginPath();
    c.moveTo(0,-116);
    c.bezierCurveTo(79,-116,130,-67,130,7); c.bezierCurveTo(130,76,84,108,0,110);
    c.bezierCurveTo(-80,110,-130,78,-130,7); c.bezierCurveTo(-129,-62,-81,-116,0,-116);
    c.closePath();
    c.fillStyle = g;
    c.fill();
    c.lineWidth = 2.25;
    c.strokeStyle = pal.line;
    c.stroke();

    roundRect(c, -111, -84, 222, 158, 67);
    c.fillStyle = '#153838'; c.fill();

    // blush
    if (p.blush > 0.01) {
      c.save();
      c.globalAlpha = clamp(p.blush, 0, 1) * 0.55;
      c.fillStyle = "#FF7C93";
      c.beginPath(); c.ellipse(-84, 30, 22, 13, 0, 0, TAU); c.fill();
      c.beginPath(); c.ellipse(84, 30, 22, 13, 0, 0, TAU); c.fill();
      c.restore();
    }

    // eyes
    var lx = p.lookX + p.cross * 0.9, rx = p.lookX - p.cross * 0.9;
    drawEye(c, -52, -10, p.eyeL, p.eyeOpen, lx, p.lookY, p.pupil, p.eyeScaleL, t);
    drawEye(c, 52, -10, p.eyeR, p.eyeOpen, rx, p.lookY, p.pupil, p.eyeScaleR, t);
    if (p.eyeL === "shade" && p.eyeR === "shade") {
      c.save();
      c.strokeStyle = "#23262F";
      c.lineWidth = 6;
      c.lineCap = "round";
      c.beginPath();
      c.moveTo(-22, -14);
      c.lineTo(22, -14);
      c.stroke();
      c.restore();
    }

    // brows
    c.save();
    c.strokeStyle = "#739f91";
    c.lineWidth = 6;
    c.lineCap = "round";
    var sides = [[-1, p.browL], [1, p.browR]];
    for (var i = 0; i < 2; i++) {
      var d = sides[i][0], len = 22 * sides[i][1];
      var by = -52 + p.browY;
      var inner = by - p.browTilt * 9 * d * -1;
      var outer = by + p.browTilt * 9 * d * -1;
      c.beginPath();
      c.moveTo(d * 52 - d * len, outer);
      c.quadraticCurveTo(d * 52, by - 5, d * 52 + d * len, inner);
      c.stroke();
    }
    c.restore();

    drawMouth(c, p.mouth, p.curve, p.open, p.width, t, p.round);
    drawExtras(c, p, t, extraA);

    // speaking sound waves
    if (p.speaking > 0.02) {
      c.save();
      c.strokeStyle = "#3ECF8E";
      c.lineCap = "round";
      for (var k = 0; k < 2; k++) {
        var a = clamp(p.speaking * 1.25 - k * 0.35, 0, 1);
        if (a <= 0) continue;
        c.globalAlpha = a * 0.75;
        c.lineWidth = 5;
        for (var dir = -1; dir <= 1; dir += 2) {
          c.beginPath();
          if (dir > 0) c.arc(158, 0, 24 + k * 16, -0.5, 0.5);
          else c.arc(-158, 0, 24 + k * 16, Math.PI - 0.5, Math.PI + 0.5);
          c.stroke();
        }
      }
      c.restore();
    }
    c.restore();
  }

  // ── animated face ──────────────────────────────────────────────────────────
  function Face(canvas, opts) {
    opts = opts || {};
    this.canvas = canvas;
    this.size = opts.size || 400;
    this.dpr = (opts.pixelSize || this.size) / this.size * Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = canvas.height = this.size * this.dpr;
    this.c = canvas.getContext("2d");
    this.c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.emotion = "neutral";
    this.mode = "idle";
    this.level = 0;
    this.levelSm = 0;
    this.levelBase = 0;
    this.lastSound = -1e9;
    this.round = 0;
    this.roundRaw = 0;
    this.roundBucket = 0;
    this.roundRawSm = 0;
    this.roundSum = 0;
    this.roundWin = 0;
    this.roundSm = 0;
    this.bucketSwitches = 0;
    this.openOut = 0;
    this.cur = targetFor("neutral");
    this.from = targetFor("neutral");
    this.to = targetFor("neutral");
    this.prog = 1;
    this.dip = 0;
    this.extraA = {};
    for (var i = 0; i < EXTRAS.length; i++) this.extraA[EXTRAS[i]] = 0;
    this.seed = Math.random() * 10;
    this.t0 = (typeof performance !== "undefined" ? performance.now() : Date.now());
    this.last = this.t0;
    this.blink = 0;
    this.blinkAt = this.t0 + 1800 + Math.random() * 2200;
    this.gaze = 0; this.gazeTarget = 0; this.gazeAt = this.t0 + 1800;
    this.running = false;
    this.raf = 0;
    this.loop = this.loop.bind(this);
  }

  Face.prototype.setEmotion = function (name, immediate) {
    if (!E[name]) name = "neutral";
    if (name === this.emotion && !immediate) return;
    this.emotion = name;
    var k;
    this.from = {};
    for (k in this.cur) this.from[k] = this.cur[k];
    this.from.extras = this.to.extras.slice();
    this.to = targetFor(name);
    this.prog = immediate ? 1 : 0;
    if (immediate) {
      for (k in this.to) this.cur[k] = this.to[k];
      this.cur.extras = this.to.extras.slice();
    }
  };

  Face.prototype.setRound = function (v) {
    this.round = clamp(Number(v) || 0, 0, 1);
    this.roundRaw = this.round;
  };

  Face.prototype.setMode = function (mode) {
    this.mode = mode === "speaking" || mode === "listening" ? mode : "idle";
  };

  Face.prototype.setLevel = function (v) {
    this.level = clamp(Number(v) || 0, 0, 1);
    this.levelTs = typeof performance !== "undefined" ? performance.now() : Date.now();
  };

  Face.prototype.resolve = function (now) {
    var dt = clamp((now - this.last) / 1000, 0, 0.05);
    this.last = now;
    var t = (now - this.t0) / 1000 + this.seed;
    var i, k;

    if (this.prog < 1) {
      this.prog = Math.min(1, this.prog + dt / TRANSITION_S);
      k = ease(this.prog);
      for (i = 0; i < NUM_KEYS.length; i++) {
        var key = NUM_KEYS[i];
        this.cur[key] = lerp(this.from[key], this.to[key], k);
      }
      for (i = 0; i < STYLE_KEYS.length; i++) {
        var sk = STYLE_KEYS[i];
        this.cur[sk] = this.prog < 0.5 ? this.from[sk] : this.to[sk];
      }
      if (this.from.eyeL !== this.to.eyeL || this.from.eyeR !== this.to.eyeR) {
        this.dip = Math.sin(this.prog * Math.PI);
      }
    } else {
      this.dip = 0;
    }
    for (i = 0; i < EXTRAS.length; i++) {
      var name = EXTRAS[i];
      var want = this.to.extras.indexOf(name) >= 0 ? 1 : 0;
      this.extraA[name] = lerp(this.extraA[name], want, 1 - Math.exp(-dt * 9));
    }

    if (now > this.blinkAt) {
      this.blink = 1;
      this.blinkAt = now + 2200 + Math.random() * 3400;
    }
    this.blink = Math.max(0, this.blink - dt / 0.17);
    // Eyelids close quickly and reopen gently; the gaze settles before another glance.
    var phase = 1 - this.blink;
    var blinkK = this.blink > 0 ? (phase < .34 ? ease(phase/.34) : 1-ease((phase-.34)/.66)) : 0;
    if (now >= this.gazeAt) {
      this.gazeTarget = this.mode === "listening" ? 0 : (Math.random()-.5)*.65;
      this.gazeAt = now + 2300 + Math.random()*2800;
    }
    this.gaze += (this.gazeTarget-this.gaze) * (1-Math.exp(-dt*9));

    if (now - (this.levelTs || 0) > 130) this.level = Math.max(0, this.level - dt * 4.5);
    // 包络平滑：只跟到音节级（起音约 50 ms，收音约 77 ms），不再逐帧抖动
    this.levelSm += (this.level - this.levelSm) * (1 - Math.exp(-dt * (this.level > this.levelSm ? 20 : 13)));
    // 慢速基线：判断是否在连续说话，连读时嘴不会在字间完全合上
    this.levelBase += (this.levelSm - this.levelBase) * (1 - Math.exp(-dt * 2.6));
    if (this.levelSm > 0.03) this.lastSound = now;
    // 圆拢度：每 0.35 s 用这段时间的平均值决定一次嘴型（扁 / 中 / 圆），带滞回；
    // 嘴型最多每 0.35 s 变一次，而且只在整段音明显偏圆或偏扁时才变，不会跟着每个字抖
    this.roundRawSm += (this.roundRaw - this.roundRawSm) * (1 - Math.exp(-dt * 8));
    this.roundSum += this.roundRawSm * dt;
    this.roundWin += dt;
    if (this.roundWin >= 0.35) {
      var avg = this.roundSum / this.roundWin;
      this.roundSum = 0;
      this.roundWin = 0;
      var want = this.roundBucket;
      if (this.roundBucket === 0) { if (avg > 0.66) want = 1; else if (avg > 0.48) want = 0.5; }
      else if (this.roundBucket === 0.5) { if (avg > 0.62) want = 1; else if (avg < 0.34) want = 0; }
      else { if (avg < 0.3) want = 0; else if (avg < 0.52) want = 0.5; }
      if (want !== this.roundBucket) {
        this.roundBucket = want;
        this.bucketSwitches += 1;
      }
    }
    this.roundSm += (this.roundBucket - this.roundSm) * (1 - Math.exp(-dt * 7));

    var p = {};
    for (k in this.cur) p[k] = this.cur[k];
    p.round = 0;
    p.lookX += this.gaze;
    p.bobY = Math.sin(t * 1.6) * 2.5 * (0.35 + p.bob);
    p.sway = Math.sin(t * 0.9) * 0.02 + p.tilt + (p.shake ? Math.sin(t * 11) * 0.007 * p.shake : 0);
    p.shakeX = p.shake ? Math.sin(t * 10) * 1.5 * p.shake : 0;
    p.breathe = 1 + Math.sin(t * 1.6) * 0.012;
    p.eyeOpen = p.eyeOpen * (1 - 0.92 * blinkK) * (1 - 0.85 * this.dip);
    p.speaking = 0;
    p.listening = 0;

    if (this.mode === "speaking") {
      var lv = this.levelSm;
      p.speaking = lv;
      // 停顿 0.28 s 内保持说话嘴型（只收小，不来回切回表情嘴）
      if (now - this.lastSound < 280) {
        var speak = clamp(this.levelBase * 2.2, 0, 1);
        var base = clamp(this.levelBase, 0, 1);
        // 开合 = 基线（整体响度）+ 相对基线的起伏（音节级），起伏放大让字与字之间有开合差
        var swing = clamp((lv - base) * 1.5, -0.28, 0.3);
        p.mouth = "talk";
        p.open = clamp(0.10 + 0.28 * base + 0.55 * swing + 0.05 * speak, 0.05, 0.48);
        p.round = this.roundSm;
      }
      p.bobY -= lv * 2;
    } else if (this.mode === "listening") {
      p.listening = clamp(this.levelSm, 0, 1);
    }
    this.openOut = p.open;
    return { p: p, t: t };
  };

  Face.prototype.loop = function () {
    if (!this.running) return;
    var now = performance.now();
    if (now - this.last < 1000/30 - 1) { this.raf = requestAnimationFrame(this.loop); return; }
    var r = this.resolve(now);
    drawFrame(this.c, this.size, r.p, r.t, this.extraA);
    this.raf = requestAnimationFrame(this.loop);
  };

  Face.prototype.start = function () {
    if (this.running) return;
    this.running = true;
    this.last = performance.now();
    this.raf = requestAnimationFrame(this.loop);
  };

  Face.prototype.stop = function () {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
  };

  Face.prototype.destroy = function () { this.stop(); };

  function renderStatic(canvas, name, opts) {
    opts = opts || {};
    var size = opts.size || 400;
    var dpr = (opts.pixelSize || size) / size * Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = canvas.height = size * dpr;
    var c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    var p = targetFor(name);
    p.bobY = 0;
    p.sway = p.tilt * 0.6;
    p.shakeX = 0;
    p.breathe = 1;
    p.speaking = 0;
    p.listening = 0;
    var extraA = {};
    for (var i = 0; i < EXTRAS.length; i++) extraA[EXTRAS[i]] = p.extras.indexOf(EXTRAS[i]) >= 0 ? 1 : 0;
    drawFrame(c, size, p, 0.8, extraA);
  }

  window.XiaoZhiFace = {
    EMOTIONS: Object.keys(E),
    create: function (canvas, opts) { return new Face(canvas, opts); },
    renderStatic: renderStatic
  };
})();
