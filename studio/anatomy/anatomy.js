import { crown, hairPieces, customCut } from "./hair.js";
// Coordinates in the head mesh's local frame. X runs across the face,
// Y is height, and Z increases from the back of the throat to the lips.
const { sin, cos, PI, exp, abs, sqrt, pow } = Math;
const clamp = (x) => Math.max(0, Math.min(1, x));
const bell = (x, width) => exp(-((x / width) ** 2));
const mix = (a, b, t) => a + (b - a) * t;

// Uniform cubic interpolation through anatomical landmarks.
function spline(rows, u) {
  const end = rows.length - 1,
    s = clamp(u) * end,
    i = Math.min(end - 1, Math.floor(s)),
    t = s - i;
  const a = rows[Math.max(i - 1, 0)],
    b = rows[i],
    c = rows[i + 1],
    d = rows[Math.min(end, i + 2)];
  return b.map(
    (x, k) =>
      x +
      0.5 *
        t *
        (c[k] -
          a[k] +
          t *
            (2 * a[k] -
              5 * x +
              4 * c[k] -
              d[k] +
              t * (3 * (x - c[k]) + d[k] - a[k]))),
  );
}

export function sculpt(T, surface) {
  const exterior = [];
  // Parametric patches retain their topology and UVs across articulations.
  function patch(m, n, color, density, point, kind = 0) {
    const geo = new T.BufferGeometry(),
      uv = [],
      idx = [];
    const p = new T.Float32BufferAttribute(
      new Float32Array((m + 1) * (n + 1) * 3),
      3,
    );
    for (let i = 0; i <= m; i++)
      for (let j = 0; j <= n; j++) {
        uv.push(i / m, j / n);
        const k = i * (n + 1) + j;
        if (i < m && j < n)
          idx.push(k, k + 1, k + n + 1, k + 1, k + n + 2, k + n + 1);
      }
    geo.setIndex(idx);
    geo.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
    geo.setAttribute("position", p);
    const mesh = surface(geo, color, density, false, kind);
    mesh.frustumCulled = false;
    if (kind > 0 && kind <= 3) {
      exterior.push(mesh);
      mesh.renderOrder = kind === 1 ? 3 : 4;
    }
    function update(fn) {
      for (let i = 0; i <= m; i++)
        for (let j = 0; j <= n; j++)
          p.setXYZ(i * (n + 1) + j, ...fn(i / m, j / n, i, j));
      p.needsUpdate = true;
      geo.computeVertexNormals();
    }
    if (point) update(point);
    update.mesh = mesh;
    return update;
  }
  const ice = [0.22, 0.63, 1],
    sky = [0.14, 0.45, 0.83],
    amber = [1, 0.505, 0.16],
    rose = [1, 0.155, 0.62],
    coral = [1, 0.325, 0.14],
    mint = [0.39, 0.93, 0.47];
  // The crown flows from an off-centre part, across the temples and behind
  // the ears. Each transverse row controls a different sweep of the hair.
  const locks = [
    [
      [0, 8.06, 1.425],
      [0.26, 8.12, 1.417],
      [0.51, 8.02, 1.303],
      [0.64, 7.813, 1.194],
      [0.685, 7.55, 1.075],
      [0.701, 7.28, 0.953],
      [0.731, 7.134, 0.84],
      [0.763, 6.996, 0.724],
    ],
    [
      [0, 8.27, 1.307],
      [0.295, 8.29, 1.335],
      [0.555, 8.16, 1.25],
      [0.713, 7.92, 1.12],
      [0.758, 7.61, 0.987],
      [0.777, 7.34, 0.86],
      [0.782, 7.18, 0.738],
      [0.76, 7.086, 0.68],
    ],
    [
      [0, 8.478, 1.027],
      [0.297, 8.466, 1.074],
      [0.584, 8.29, 1.036],
      [0.766, 8.02, 0.93],
      [0.832, 7.69, 0.833],
      [0.833, 7.46, 0.715],
      [0.795, 7.38, 0.564],
      [0.742, 7.369, 0.51],
    ],
    [
      [0, 8.556, 0.714],
      [0.32, 8.525, 0.733],
      [0.61, 8.33, 0.73],
      [0.78, 8.078, 0.686],
      [0.854, 7.768, 0.6],
      [0.848, 7.58, 0.458],
      [0.814, 7.45, 0.361],
      [0.76, 7.31, 0.315],
    ],
    [
      [0, 8.54, 0.376],
      [0.326, 8.47, 0.4],
      [0.61, 8.293, 0.404],
      [0.78, 8.045, 0.402],
      [0.856, 7.759, 0.34],
      [0.847, 7.52, 0.235],
      [0.8, 7.27, 0.18],
      [0.737, 7.09, 0.182],
    ],
    [
      [0, 8.42, 0.065],
      [0.313, 8.36, 0.092],
      [0.556, 8.224, 0.107],
      [0.735, 7.986, 0.094],
      [0.823, 7.648, 0.079],
      [0.835, 7.36, 0.047],
      [0.789, 7.046, 0.027],
      [0.687, 6.799, 0.146],
    ],
    [
      [0, 8.21, -0.198],
      [0.3, 8.165, -0.17],
      [0.51, 8.046, -0.154],
      [0.665, 7.84, -0.154],
      [0.753, 7.53, -0.163],
      [0.775, 7.197, -0.171],
      [0.719, 6.926, -0.148],
      [0.575, 6.528, 0.083],
    ],
    [
      [0, 7.91, -0.394],
      [0.25, 7.86, -0.376],
      [0.419, 7.726, -0.368],
      [0.519, 7.513, -0.365],
      [0.621, 7.28, -0.351],
      [0.633, 7.003, -0.33],
      [0.596, 6.714, -0.279],
      [0.462, 6.32, -0.038],
    ],
    [
      [0, 7.557, -0.495],
      [0.155, 7.52, -0.491],
      [0.277, 7.413, -0.49],
      [0.365, 7.229, -0.492],
      [0.398, 7.046, -0.475],
      [0.414, 6.809, -0.427],
      [0.399, 6.534, -0.35],
      [0.332, 6.237, -0.176],
    ],
    [
      [0, 7.18, -0.52],
      [0.035, 7.088, -0.513],
      [0.07, 6.943, -0.504],
      [0.11, 6.804, -0.48],
      [0.155, 6.648, -0.454],
      [0.193, 6.486, -0.402],
      [0.218, 6.304, -0.321],
      [0.21, 6.204, -0.259],
    ],
    [
      [0, 6.846, -0.48],
      [0, 6.733, -0.457],
      [0, 6.628, -0.436],
      [0, 6.527, -0.412],
      [0, 6.426, -0.384],
      [0, 6.317, -0.339],
      [0, 6.224, -0.295],
      [0, 6.14, -0.246],
    ],
  ];
  const caps = [],
    styles = new Map();
  function variant(style, mesh) {
    if (!styles.has(style)) styles.set(style, []);
    styles.get(style).push(mesh);
  }
  const dress = hairPieces(patch, spline, sky);
  let style = "pony";
  function hairStyle(next, visible) {
    style = next;
    dress(style, visible);
    for (const [key, meshes] of styles) {
      for (const mesh of meshes) {
        mesh.userData.hidden = key !== style;
        mesh.visible = visible && key === style;
      }
    }
    for (const [mesh, shape] of caps) {
      mesh.mesh.userData.hidden = style === "shaved";
      mesh.mesh.visible = visible && style !== "shaved";
      if (style !== "shaved") mesh(shape);
    }
  }
  for (const side of [-1, 1]) {
    const rows = Array.from({ length: 97 }, (_, i) =>
      locks.map((row) => spline(row, i / 96)),
    );
    const cap = patch(96, 160, sky, [24, 62], null, 1);
    caps.push([
      cap,
      (u, v, i) => {
        const [x, y, z] = spline(rows[i], v);
        const flow =
          v + 0.016 * sin(6 * u + 9 * v) + 0.012 * sin(11 * u - 6 * v);
        const ridge =
          (0.016 * sin(PI * flow * 19) +
            0.005 * cos(PI * flow * 47) +
            0.002 * sin(PI * flow * 125)) *
          sin(PI * u);
        if (customCut(style)) return crown(style, side, x, y, z, u, v, ridge);
        const short = ["crop", "sweep", "coil", "pixie"].includes(style);
        const fringe = bell(v, 0.155) * sin(PI * u);
        const wave = style === "wave";
        const close = style === "crop";
        const curl =
          style === "coil"
            ? (0.084 + 0.028 * sin(41 * u + 12 * v) * cos(75 * v + 6 * u)) *
              clamp((y - 7.24) * 1.65)
            : 0;
        const part =
          style === "sweep"
            ? -0.29
            : style === "pixie"
              ? 0.31
              : short
                ? 0
                : wave
                  ? -0.12
                  : 0.115;
        const quiff =
          style === "sweep"
            ? 0.14
            : style === "pixie"
              ? 0.128
              : short
                ? 0.008
                : 0.068;
        const lift = bell(v, 0.285) * sin(PI * u) * quiff * (1 - side * 0.47);
        const bangs =
          style === "bob"
            ? 0.29 * bell(u - 0.28, 0.3)
            : style === "pixie"
              ? 0.35 * bell(u - 0.375, 0.19) * (1 - side * 0.64)
              : short
                ? -0.085
                : 0.115 * bell(u - 0.36, 0.145) * (1 - side * 0.5);
        const volume =
          1 + (close ? 0.3 : 1) * ridge + curl + (wave ? 0.052 : 0);
        const swept = short ? clamp((u - 0.43) * 2) * bell(v, 0.19) : 0;
        return [
          side * x * volume + part * (1 - u) ** 2 * bell(v, 0.46),
          7.36 +
            (y - 7.36) * volume +
            lift -
            bangs * bell(v, 0.068) +
            0.115 * swept,
          0.5 +
            (z - 0.5) * volume +
            lift * 0.5 -
            0.128 * swept +
            0.036 * fringe -
            0.062 * bell(v, 0.13) * bell(u - 0.55, 0.18),
        ];
      },
    ]);
    // Tapered brow, lids, tear line and alar crease.
    function detail(rows, color, kind = 2) {
      patch(
        48,
        10,
        color,
        [20, 4],
        (u, v) => {
          const [x, y, z, r] = spline(rows, u),
            a = v * PI * 2;
          return [side * x, y + r * cos(a), z + r * 0.66 * sin(a)];
        },
        kind,
      );
    }
    detail(
      [
        [0.119, 7.457, 1.501, 0.002],
        [0.15, 7.458, 1.494, 0.023],
        [0.265, 7.5, 1.46, 0.026],
        [0.397, 7.514, 1.402, 0.019],
        [0.493, 7.484, 1.348, 0.013],
        [0.573, 7.407, 1.27, 0.001],
      ],
      ice,
    );
    detail(
      [
        [0.16, 7.241, 1.431, 0.002],
        [0.217, 7.31, 1.43, 0.01],
        [0.32, 7.345, 1.43, 0.014],
        [0.41, 7.32, 1.403, 0.012],
        [0.473, 7.25, 1.37, 0.008],
        [0.52, 7.256, 1.327, 0],
      ],
      ice,
    );
    detail(
      [
        [0.16, 7.241, 1.431, 0.001],
        [0.24, 7.219, 1.421, 0.006],
        [0.34, 7.212, 1.42, 0.008],
        [0.427, 7.234, 1.391, 0.007],
        [0.485, 7.25, 1.36, 0.001],
      ],
      ice,
    );
    detail(
      [
        [0.184, 7.332, 1.428, 0],
        [0.265, 7.38, 1.437, 0.004],
        [0.372, 7.39, 1.404, 0.005],
        [0.48, 7.31, 1.364, 0],
      ],
      sky,
    );
    detail(
      [
        [0.033, 6.826, 1.599, 0.002],
        [0.078, 6.845, 1.597, 0.009],
        [0.133, 6.842, 1.564, 0.008],
        [0.161, 6.861, 1.535, 0.006],
        [0.143, 6.918, 1.534, 0.001],
      ],
      ice,
    );
    patch(
      44,
      20,
      [0.036, 0.13, 0.24],
      [1, 1],
      (u, v) => {
        const t = sin(PI * u);
        return [
          side * (0.16 + 0.324 * u),
          7.241 + 0.009 * u + t * (0.136 * v - 0.045),
          1.43 - 0.065 * u ** 3 + 0.013 * t * sin(v * PI),
        ];
      },
      3,
    );
  }
  // Gather the hair at the occiput. A rotating cross-section follows the
  // bend over the tie, then fans into tapered, gently twisting locks.
  const tail = [
    [0, 7.41, -0.36, 0.172, 0.18, 0],
    [0, 7.45, -0.53, 0.136, 0.135, 0],
    [0, 7.48, -0.635, 0.105, 0.11, 0.05],
    [0.014, 7.48, -0.76, 0.166, 0.157, 0.38],
    [0.026, 7.373, -0.882, 0.205, 0.187, 1.08],
    [0.023, 7.15, -0.919, 0.204, 0.187, 1.55],
    [-0.012, 6.8, -0.891, 0.216, 0.209, 1.67],
    [-0.022, 6.456, -0.862, 0.219, 0.196, 1.5],
    [0.027, 6.134, -0.918, 0.21, 0.165, 1.27],
    [0.05, 5.865, -0.986, 0.149, 0.117, 1.4],
    [0.038, 5.602, -0.973, 0.067, 0.072, 1.78],
    [0.017, 5.416, -0.89, 0.004, 0.004, 1.94],
  ];
  variant(
    "pony",
    patch(
      106,
      112,
      sky,
      [35, 40],
      (u, v) => {
        const [x, y, z, w, h, bend] = spline(tail, u);
        const a = 2 * PI * v + 0.38 * sin(u * 6) + 0.15 * sin(u * 15);
        const r =
          1 +
          (0.07 * cos(9 * a + 3 * u) + 0.047 * sin(17 * a)) *
            clamp((u - 0.16) * 8);
        return [
          x + w * r * cos(a),
          y + h * r * sin(a) * cos(bend) + 0.147 * sin(7 * a) * u ** 7,
          z + h * r * sin(a) * sin(bend),
        ];
      },
      1,
    ).mesh,
  );
  variant(
    "pony",
    patch(
      12,
      64,
      [0.19, 0.5, 0.83],
      [5, 24],
      (u, v) => [
        0.146 * cos(2 * PI * v),
        7.471 + 0.15 * sin(2 * PI * v),
        -0.549 - 0.088 * u,
      ],
      2,
    ).mesh,
  );
  // A wrapped chignon and two different lengths of layered, hanging hair.
  variant(
    "bun",
    patch(
      76,
      76,
      sky,
      [26, 32],
      (u, v) => {
        const theta = 2 * PI * v + u * 3.2;
        const r = sin(PI * u) * (0.31 + 0.021 * cos(11 * theta - 21 * u));
        return [
          r * sin(theta),
          7.794 + r * cos(theta) + 0.06 * cos(PI * u),
          -0.425 + 0.31 * cos(PI * u),
        ];
      },
      1,
    ).mesh,
  );
  for (const cut of ["wave", "bob"]) {
    const long = cut === "wave";
    variant(
      cut,
      patch(
        92,
        128,
        sky,
        [24, 60],
        (u, v) => {
          const a = (v - 0.5) * PI * (1.13 + 0.27 * u);
          const ends = long
            ? 0.19 * cos(17 * a) + 0.095 * sin(7 * a)
            : 0.056 * cos(32 * a);
          const ripples =
            (long ? 0.047 : 0.017) * sin(13 * u + 5 * a) +
            0.017 * cos(25 * a + 2 * u);
          const radius =
            0.84 +
            0.059 * sin(PI * u) +
            ripples -
            0.059 * u -
            0.21 * (1 - clamp(u * 3));
          return [
            radius * sin(a) + 0.026 * sin(u * 9),
            7.94 -
              (long ? 2.52 : 1.566) * u +
              ends * u ** 6 -
              (0.23 * (1 - u) * abs(a)) / 2,
            0.421 -
              (1.012 - 0.18 * u + ripples - 0.24 * (1 - clamp(u * 4))) *
                cos(a) +
              0.127 * u * sin(a) ** 2,
          ];
        },
        1,
      ).mesh,
    );
  }
  // Transverse sections [depth, dorsal height, ventral height, half-width].
  // Shaping the dorsal and ventral contours independently keeps the root
  // attached to the floor of the mouth when the blade or tip lifts.
  function organ(color, rows, groove = 0) {
    const write = patch(60, 48, color, [32, 30]);
    function shape(sections) {
      const samples = Array.from({ length: 61 }, (_, i) =>
        spline(sections, i / 60),
      );
      write((u, v, i) => {
        const [z, top, bottom, width] = samples[i],
          a = v * PI * 2;
        const x = sin(a),
          d = cos(a);
        const h = mix(
          bottom,
          top,
          0.5 + 0.5 * Math.sign(d) * pow(abs(d), 0.77),
        );
        return [
          width * x,
          h - groove * bell(x, 0.24) * Math.max(d, 0) * sin(u * PI),
          z,
        ];
      });
    }
    if (rows) shape(rows);
    return shape;
  }
  const palate = organ(amber);
  const tongue = organ(coral, null, 0.018);
  const epiglottis = organ(mint);
  const floor = organ([0.94, 0.46, 0.2]);
  const uvula = organ([1, 0.59, 0.19]);
  // Posterior pharyngeal wall curves around the airway, open anteriorly.
  patch(
    54,
    28,
    [0.84, 0.35, 0.17],
    [32, 16],
    (u, v) => {
      const a = (v - 0.5) * PI * 0.93,
        arch = clamp((u - 0.77) / 0.23);
      return [
        (0.112 + 0.07 * u) * sin(a),
        6.061 + 0.89 * u - 0.068 * arch * arch,
        0.49 + 0.048 * u - (0.099 + 0.041 * u) * cos(a) + 0.193 * arch * arch,
      ];
    },
    4,
  );
  // Paired dental arches. The alveolar ridge lies just behind the incisors.
  const lower = [];
  for (const upper of [true, false]) {
    for (let j = -7; j < 7; j++) {
      const k = abs(j + 0.5);
      const tooth = patch(
        24,
        12,
        [0.81, 0.91, 1],
        [5, 4],
        (u, v) => {
          const a = u * 2 * PI;
          const round = (x) => Math.sign(x) * pow(abs(x), 0.45);
          const radius = 0.93 - 0.23 * (2 * v - 1) ** 4;
          const t = (j + 0.5 + 0.484 * round(sin(a)) * radius) / 7;
          const x = 0.267 * sin(t * 1.41);
          const z =
            1.489 -
            0.462 * t * t +
            0.034 * round(cos(a)) * radius -
            (upper ? 0 : 0.03);
          const height = 0.076 - 0.038 * clamp(k / 6);
          return [
            x,
            6.621 + (upper ? 1 : -1) * (v * height + 0.002 + 0.007 * t * t),
            z,
          ];
        },
        5,
      );
      if (!upper) lower.push(tooth.mesh);
    }
  }
  // Flared laryngeal inlet, vocal ligament margins and tracheal cartilages.
  function vertical(rows, color, density, kind = 0) {
    const samples = Array.from({ length: 49 }, (_, i) => spline(rows, i / 48));
    return patch(
      48,
      40,
      color,
      density,
      (u, v, i) => {
        const [y, z, w, d] = samples[i],
          a = 2 * PI * v;
        const ring = 0.006 * sin((y - 5.2) * 105) * clamp((6 - y) * 12);
        return [(w + ring) * sin(a), y, (d + ring) * cos(a) + z];
      },
      kind,
    );
  }
  const throat = vertical(
    [
      [5.23, 0.412, 0.096, 0.087],
      [5.56, 0.438, 0.097, 0.084],
      [5.81, 0.476, 0.096, 0.086],
      [5.955, 0.5, 0.099, 0.09],
      [6.004, 0.507, 0.117, 0.105],
      [6.065, 0.515, 0.081, 0.083],
      [6.123, 0.52, 0.127, 0.098],
      [6.215, 0.52, 0.143, 0.112],
      [6.29, 0.528, 0.159, 0.117],
      [6.39, 0.535, 0.175, 0.125],
      [6.538, 0.543, 0.188, 0.123],
      [6.68, 0.556, 0.196, 0.111],
      [6.81, 0.563, 0.192, 0.094],
    ],
    [0.22, 0.57, 0.91],
    [42, 24],
    4,
  );
  const throatAttr = throat.mesh.geometry.attributes.position;
  const restThroat = throatAttr.array.slice();
  // Superior and inferior nasal passages and paired lateral conchae.
  const passages = [];
  for (const side of [-1, 1]) {
    for (const height of [0, 0.092]) {
      const rows = [
        [0.54, 6.833, 0.042, 0.061],
        [0.675, 6.888, 0.086, 0.09],
        [0.86, 6.897, 0.097, 0.104],
        [1.129, 6.914, 0.097, 0.1],
        [1.345, 6.932, 0.059, 0.079],
        [1.472, 6.911, 0.041, 0.058],
        [1.553, 6.842, 0.023, 0.041],
      ];
      const samples = Array.from({ length: 43 }, (_, i) =>
        spline(rows, i / 42),
      );
      const nose = patch(
        42,
        18,
        [0.18, 0.54, 0.94],
        [23, 9],
        (u, v, i) => {
          const [z, y, r, w] = samples[i];
          const a = PI * (v - 0.41);
          return [
            side * (0.026 + w * cos(a)),
            y + r * 0.68 * sin(a) + height * sin(PI * u),
            z,
          ];
        },
        6,
      );
      passages.push(nose.mesh);
    }
    patch(40, 20, amber, [18, 10], (u, v) => {
      const a = u * 1.95,
        w = 0.145 + 0.052 * v;
      return [
        side * w * sin(a),
        5.954 +
          0.216 * v +
          0.04 * u -
          0.047 * bell(u, 0.16) * v +
          0.092 * v ** 6 * u ** 5,
        0.507 + (0.123 + 0.056 * v) * cos(a) + 0.018 * (1 - u),
      ];
    });
    patch(24, 12, mint, [10, 6], (u, v) => [
      side * (0.008 + 0.045 * (1 - u) + 0.065 * v),
      6.073 + 0.025 * sin(PI * v),
      0.44 + 0.15 * u,
    ]);
  }
  const upperLip = patch(64, 36, rose, [44, 18]);
  const lowerLip = patch(64, 36, rose, [44, 18]);
  function articulate(a) {
    const aperture = clamp((a[15] - 0.028) / 0.57);
    const back = clamp((0.37 - Math.min(a[6], a[7], a[8])) / 0.26);
    const rounding =
      back *
      clamp((a[8] - 0.064) / 0.041) *
      clamp((0.46 - a[15]) / 0.24) *
      clamp((a[14] - 0.23) / 0.13);
    const closure = clamp((0.18 - a[15]) / 0.15);
    const jaw = 0.218 * aperture ** 1.45 + 0.011 * (1 - closure);
    const protrude = 0.107 * rounding;
    const width =
      0.272 - 0.095 * rounding + 0.033 * clamp((0.26 - a[12]) / 0.17);
    const gap = 0.213 * aperture ** 1.42 + 0.021 * rounding;
    for (const sign of [1, -1]) {
      const update = sign > 0 ? upperLip : lowerLip;
      update((u, v) => {
        const q = 2 * u - 1,
          f = clamp(1 - q * q),
          edge = pow(f, 0.72);
        const arc = 2 * PI * v;
        const cupid = 0.022 * bell(abs(q) - 0.29, 0.21) - 0.004 * bell(q, 0.15);
        const thickness =
          edge * (sign > 0 ? 0.085 + cupid : 0.098 - 0.019 * q * q);
        const seam =
          6.622 -
          0.37 * jaw * (1 - edge) +
          0.011 * q * q +
          0.005 * cos(3 * PI * q) * edge;
        const y =
          seam +
          sign *
            (edge * gap * (sign > 0 ? 0.16 : 0.84) +
              thickness * (1 + cos(arc)) * 0.5);
        const z =
          1.418 +
          0.16 * f +
          protrude * edge +
          0.063 * sin(arc) * sqrt(f) +
          0.012 * edge * cos(arc);
        return [q * width, y, z];
      });
    }
    for (const mesh of lower) mesh.position.y = -jaw;
    // The acoustic profile is continuous across consonant transitions.
    const stop = clamp((0.094 - a[12]) / 0.048) * clamp((0.27 - a[15]) / 0.06);
    const nasal = clamp(
      stop * clamp((a[14] - 0.16) / 0.06) +
        clamp((0.03 - a[15]) / 0.015) * clamp((0.075 - a[14]) / 0.02) +
        clamp((0.065 - a[8]) / 0.02) * clamp((0.225 - a[15]) / 0.016),
    );
    const velum = 0.097 * nasal;
    for (const passage of passages)
      passage.material.uniforms.nasal.value = nasal;
    for (let i = 0; i < throatAttr.count; i++) {
      const j = i * 3,
        y = restThroat[j + 1],
        z = restThroat[j + 2];
      const distance = clamp((y - 6.06) / 0.54) * 5;
      const k = Math.floor(distance);
      const area = mix(a[k], a[k + 1], distance - k);
      const gain = 1 + (sqrt(area / 0.32) - 1) * clamp((y - 5.985) * 14);
      throatAttr.setXYZ(
        i,
        restThroat[j] * gain,
        y,
        z + (z - 0.524) * (gain - 1),
      );
    }
    throatAttr.needsUpdate = true;
    palate([
      [0.554, 6.636 - velum, 6.636 - velum, 0.002],
      [0.595, 6.705 - velum, 6.637 - velum, 0.071],
      [0.685, 6.763 - velum * 0.68, 6.695 - velum * 0.76, 0.16],
      [0.813, 6.796, 6.735, 0.218],
      [1.025, 6.819, 6.762, 0.258],
      [1.225, 6.811, 6.748, 0.263],
      [1.378, 6.787, 6.684, 0.202],
      [1.467, 6.762, 6.674, 0.155],
      [1.522, 6.716, 6.716, 0.001],
    ]);
    uvula([
      [0.572, 6.586 - velum, 6.586 - velum, 0.001],
      [0.59, 6.652 - velum, 6.567 - velum, 0.026],
      [0.613, 6.678 - velum, 6.603 - velum, 0.035],
      [0.63, 6.659 - velum, 6.659 - velum, 0.001],
    ]);
    const root = 0.61 + 0.37 * (a[3] - 0.19);
    const lift = (i, roof, scale) =>
      roof -
      Math.max(0.003, a[i] * scale - 0.018) -
      0.21 * jaw * clamp((i - 9) / 3) * clamp(a[i] * 3);
    const tip = 1.391 - 0.104 * rounding + 0.046 * clamp((0.18 - a[14]) / 0.13);
    tongue([
      [root - 0.012, 6.302, 6.302, 0.001],
      [root + 0.074 * (a[2] - 0.3), 6.414, 6.231, 0.116],
      [
        root + 0.057 + 0.12 * (a[4] - 0.29),
        6.495 - 0.15 * (a[5] - 0.25),
        6.175,
        0.17,
      ],
      [0.814, lift(7, 6.733, 0.48), 6.183, 0.209],
      [0.956, lift(8, 6.762, 0.44), 6.246 - 0.21 * jaw, 0.241],
      [1.09, lift(9, 6.774, 0.48), 6.301 - 0.49 * jaw, 0.24],
      [1.204, lift(10, 6.752, 0.53), 6.349 - 0.62 * jaw, 0.218],
      [mix(1.215, tip, 0.36), lift(11, 6.723, 0.57), 6.397 - 0.78 * jaw, 0.185],
      [
        mix(1.215, tip, 0.72),
        lift(12, 6.702, 0.61) + 0.059 * stop,
        6.435 - 0.82 * jaw + 0.09 * clamp((0.22 - a[12]) / 0.19),
        0.142,
      ],
      [
        tip,
        lift(13, 6.676, 0.58) + 0.054 * stop,
        lift(13, 6.676, 0.58) + 0.054 * stop - 0.052,
        0.086,
      ],
      [
        tip + 0.019,
        lift(13, 6.653, 0.58) + 0.054 * stop,
        lift(13, 6.653, 0.58) + 0.054 * stop,
        0.001,
      ],
    ]);
    floor([
      [0.603, 6.16, 6.16, 0.001],
      [0.702, 6.234, 6.104, 0.134],
      [0.88, 6.283, 6.128, 0.228],
      [1.088, 6.34 - 0.4 * jaw, 6.166 - 0.46 * jaw, 0.252],
      [1.27, 6.402 - 0.68 * jaw, 6.21 - 0.72 * jaw, 0.224],
      [1.4, 6.493 - jaw, 6.32 - jaw, 0.17],
      [1.463, 6.51 - jaw, 6.433 - jaw, 0.118],
      [1.485, 6.49 - jaw, 6.49 - jaw, 0.001],
    ]);
    const tilt = 0.085 * (a[3] - 0.2);
    epiglottis([
      [0.486 + tilt, 6.306, 6.306, 0.002],
      [0.51 + tilt, 6.33, 6.268, 0.077],
      [0.563, 6.278, 6.19, 0.084],
      [0.588, 6.216, 6.137, 0.058],
      [0.61, 6.164, 6.164, 0.001],
    ]);
    return { jaw, protrude, width };
  }
  return { articulate, exterior, hairStyle };
}
