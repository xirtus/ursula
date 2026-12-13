// Crown descriptors: part offset, fringe depth, lift, volume, curl amplitude.
// The same two scalp meshes are reused every time the singer changes.
const cuts = {
  braids: [0, 0.04, 0.035, 0.038, 0.018],
  part: [-0.18, 0.25, 0.09, 0.012, 0.003],
  undercut: [0.29, 0.32, 0.09, 0.016, 0.005],
  twins: [0.05, 0.34, 0.03, 0.015, 0.006],
  veil: [0, 0.44, 0.012, 0.008, 0],
  tousle: [-0.11, 0.21, 0.07, 0.03, 0.036],
  temples: [0, -0.14, 0, -0.025, 0.002],
  ribbon: [0.17, 0.27, 0.032, 0.025, 0.004],
  roll: [-0.32, 0.19, 0.096, 0.046, 0.018],
  cloud: [0, 0.18, 0.025, 0.132, 0.055],
  crown: [0, 0.09, 0.025, 0.026, 0.007],
  crest: [0, -0.12, 0, -0.02, 0.002],
  fan: [-0.05, 0.4, 0.01, 0.016, 0.002],
  tails: [0.18, 0.29, 0.03, 0.012, 0.01],
  plait: [-0.22, 0.17, 0.061, 0.021, 0.009],
  shag: [0.19, 0.32, 0.045, 0.036, 0.027],
  cascade: [0, 0.145, 0.067, 0.04, 0.016],
};
const { PI, cos, sin, abs, exp } = Math;
const tau = 2 * PI;
const bell = (x, w) => exp(-((x / w) ** 2));
export function crown(style, side, x, y, z, u, v, ridge) {
  const [part, depth, lift, volume, texture] = cuts[style];
  const front = bell(v, 0.125);
  const curls = texture * sin(34 * u + 7 * v) * cos(64 * v + 3 * u);
  const crest =
    style === "crest"
      ? 0.236 * bell(x, 0.18) * bell(y - 8.4, 0.54) * (1 + 0.19 * cos(66 * v))
      : 0;
  const size = 1 + volume + ridge * 0.68 + curls;
  const asymmetric =
    style === "undercut" || style === "roll" || style === "ribbon";
  const fall =
    style === "veil" || style === "fan"
      ? 1 - 0.58 * u ** 3
      : asymmetric
        ? (0.93 - 0.64 * side) * bell(u - 0.36, 0.26)
        : 0.29 + 0.79 * bell(u - 0.34, 0.29);
  const fringe = depth * front * fall * (1 + 0.064 * sin(29 * u + side * 4));
  return [
    side * x * size + part * (1 - u) ** 2 * bell(v, 0.42),
    7.36 +
      (y - 7.36) * size +
      crest +
      lift * bell(v, 0.19) * sin(PI * u) -
      fringe,
    0.5 +
      (z - 0.5) * (1 + (size - 1) * (1 - 0.53 * front)) +
      fringe * 0.26 +
      0.03 * front,
  ];
}
// Pool the extra meshes so switching between the 17 designs does not
// accumulate WebGL buffers. A section follows the centre line of a lock.
export function hairPieces(patch, spline, sky) {
  const pool = [];
  let count = 0;
  function add(fn) {
    const write = (pool[count] ??= patch(48, 36, sky, [18, 24], null, 1));
    count++;
    write(fn);
  }
  function knot(x, y, z, w, h, d) {
    add((u, v) => {
      const angle = tau * v + 3.6 * u;
      const r = sin(PI * u) * (1 + 0.064 * sin(11 * angle - 29 * u));
      return [
        x + w * r * sin(angle),
        y + h * r * cos(angle),
        z + d * cos(PI * u),
      ];
    });
  }
  function lock(path, phase = 0, twist = 0) {
    const controls = path.map(([x, y, z, w, d = w]) => [x, y, z, w, d]);
    const sections = Array.from({ length: 49 }, (_, i) =>
      spline(controls, i / 48),
    );
    add((u, v, i) => {
      const [x, y, z, w, d] = sections[i];
      const a = tau * v + sin(8 * u + phase) * 0.36;
      const r = 1 + 0.078 * sin(8 * a + u * 6);
      const t = phase + twist * u;
      return [
        x + w * (cos(a) * r + (twist ? 0.84 * sin(t) : 0)),
        y,
        z + d * (sin(a) * r + (twist ? 0.46 * cos(t) : 0)),
      ];
    });
  }
  function curtain(length, amp, layered) {
    for (const side of [-1, 1]) {
      add((u, v) => {
        const a = v * (style === "cascade" ? 2.1 : 2.22);
        const curl = amp * sin(10 * u + 6 * a + side * v);
        const r =
          0.62 +
          0.253 * sin(Math.min(1, u * 3) * 1.57) +
          curl +
          0.024 * cos(17 * a + u * 5);
        const tip = (0.04 + amp) * sin(18 * a + side) + 0.075 * cos(7 * a);
        return [
          side * (r * sin(a) + 0.034 * sin(u * 6) * v),
          7.99 -
            u * length +
            u ** 5 * (tip + (layered ? 0.45 * v : 0)) -
            0.32 * (1 - u) * v,
          0.405 - (r + 0.143 - 0.14 * u) * cos(a) + 0.118 * u * v,
        ];
      });
    }
  }
  function braid(path) {
    for (let i = 0; i < 3; i++) lock(path, (i * tau) / 3, 24);
  }
  function styleHair(style, visible) {
    count = 0;
    if (style === "braids") {
      for (const side of [-1, 1])
        braid([
          [side * 0.55, 7.54, 0.24, 0.036],
          [side * 0.68, 7.14, 0.08, 0.093],
          [side * 0.68, 6.61, 0.172, 0.09],
          [side * 0.63, 6.02, 0.34, 0.069],
          [side * 0.68, 5.59, 0.54, 0.014],
        ]);
    }
    if (style === "twins" || style === "tails") {
      for (const s of [-1, 1]) {
        if (style === "twins") knot(0.572 * s, 8.186, 0.2, 0.307, 0.307, 0.321);
        else
          lock([
            [0.55 * s, 7.98, 0.24, 0.033],
            [0.72 * s, 7.875, 0.095, 0.146],
            [0.908 * s, 7.605, 0.008, 0.192],
            [0.96 * s, 7.16, -0.076, 0.187],
            [0.94 * s, 6.65, -0.128, 0.146],
            [1.04 * s, 6.14, -0.163, 0.086],
            [1.096 * s, 5.985, -0.17, 0.004],
          ]);
      }
    }
    if (style === "veil") curtain(2.54, 0.013, false);
    if (style === "fan") curtain(1.545, 0.012, false);
    if (style === "shag") curtain(1.81, 0.061, true);
    if (style === "cascade") curtain(2.57, 0.098, true);
    if (style === "roll") curtain(1.53, 0.09, true);
    if (style === "cloud") curtain(1.48, 0.074, false);
    if (style === "crown" || style === "plait") {
      knot(
        0,
        style === "crown" ? 8.045 : 7.125,
        style === "crown" ? -0.335 : -0.431,
        0.39,
        0.344,
        0.352,
      );
      if (style === "crown") {
        for (let i = 0; i < 3; i++)
          add((u, v) => {
            const a = (u - 0.5) * PI * 1.19,
              b = tau * v,
              c = (tau * i) / 3 + 44 * u;
            const r = 0.86 + 0.039 * cos(c) + 0.05 * sin(b);
            return [
              r * sin(a),
              7.728 + 0.33 * cos(a) + 0.04 * sin(c) + 0.057 * cos(b),
              0.54 + r * cos(a),
            ];
          });
      } else
        braid([
          [0, 7.15, -0.496, 0.069],
          [-0.085, 6.87, -0.666, 0.131],
          [-0.2, 6.365, -0.695, 0.113],
          [-0.302, 5.83, -0.567, 0.092],
          [-0.27, 5.425, -0.645, 0.009],
        ]);
    }
    if (style === "ribbon") {
      lock([
        [0, 8.402, -0.336, 0.013],
        [0, 8.315, -0.505, 0.19],
        [0, 8.1, -0.73, 0.244],
        [0.03, 7.66, -0.81, 0.2],
        [0.048, 7.06, -0.765, 0.179],
        [0, 6.6, -0.706, 0.118],
        [0, 6.23, -0.875, 0.007],
      ]);
      knot(0, 8.182, -0.272, 0.18, 0.14, 0.19);
    }
    if (
      style === "tousle" ||
      style === "part" ||
      style === "undercut" ||
      style === "shag"
    ) {
      for (let i = 0; i < 5; i++) {
        const side = style === "undercut" ? -1 : i % 2 ? 1 : -1;
        const x = side * (0.127 + 0.094 * i);
        const depth =
          style === "undercut" ? 0.157 : style === "shag" ? 0.132 : 0.046;
        const z = 1.5 - 0.81 * x * x;
        lock([
          [x * 0.54, 8.252, 1.13, 0.001],
          [x * 0.8, 8.099, z - 0.132, 0.087],
          [x, 7.954, z, 0.086, 0.072],
          [x + side * 0.06, 7.79 + 0.064 * sin(8 * i) - depth, z - 0.05, 0.001],
        ]);
      }
    }
    for (const [i, item] of pool.entries()) {
      item.mesh.userData.hidden = i >= count;
      item.mesh.visible = visible && i < count;
    }
  }
  return styleHair;
}
export const customCut = (style) => Object.hasOwn(cuts, style);
