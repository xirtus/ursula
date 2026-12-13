import { identity, morph } from "./identities.js";
import { sculpt } from "./anatomy.js";
import * as T from "./vendor/three.js";

export async function mountHead(canvas) {
  const renderer = new T.WebGLRenderer({
    canvas,
    alpha: true,
    antialias: true,
  });
  const scene = new T.Scene(),
    head = new T.Group(),
    camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 30);
  scene.add(head);
  camera.position.z = 10;
  const shape = { value: new Float32Array(identity(0).shape) };
  const features = { value: [0, 0] };
  const hairLight = { value: new T.Vector3(0.14, 0.45, 0.83) };
  function surface(geometry, color, density, skin = false, kind = 0) {
    const mat = new T.ShaderMaterial({
      transparent: true,
      depthWrite: !skin && kind < 4,
      side: skin ? 0 : T.DoubleSide,
      uniforms: {
        shape,
        features,
        hairLight,
        kind: { value: kind },
        nasal: { value: 0 },
        color: { value: new T.Vector3(...color) },
        density: { value: density },
        skin: { value: skin },
      },
      vertexShader: `
        ${morph}
        varying vec3 n,p;
        varying vec2 grid;
        void main(){
          n=normalMatrix*normal;
          p=position;
          grid=uv;
          gl_Position=projectionMatrix*modelViewMatrix*vec4(sculptFace(position),1.);
        }`,
      fragmentShader: `
        varying vec3 n,p;
        varying vec2 grid;
        uniform float shape[6];
        uniform vec3 color,hairLight;
        uniform vec2 density;
        uniform bool skin; uniform int kind; uniform float nasal;
        void main(){
          vec2 v=grid*density;
          vec2 d=max(fwidth(v),vec2(.0001));
          vec2 line=(1.-smoothstep(vec2(.0),vec2(1.15),abs(fract(v+.5)-.5)/d))*(1.-smoothstep(vec2(.16),vec2(.65),d));
          if(skin){
            line *= 1.-smoothstep(vec2(.1),vec2(.49),grid);
            line=pow(line,vec2(1.55));
          }
          float wire=max(line.x,line.y);
          vec3 N=normalize(n);
          float rim=pow(1.-abs(N.z),skin?2.2:2.4);
          float light=max(0.,dot(N,normalize(vec3(.35,.8,.45))));
          if(kind==1){
            float flow=grid.y+.016*sin(6.*grid.x+9.*grid.y)+.012*sin(11.*grid.x-6.*grid.y);
            float fibers=.5+.5*sin(flow*1080.);
            float locks=.5+.5*cos(flow*59.69);
            float glint=pow(max(0.,dot(N,normalize(vec3(-.32,.82,.56)))),6.);
            float edge=exp(-grid.y*170.)+exp(-grid.x*145.);
            float intensity=.058+.1*locks+.066*fibers+.11*wire+.36*glint+.71*rim+.88*edge;
            gl_FragColor=vec4(hairLight*intensity+vec3(.14,.19,.23)*(glint+rim+edge),.49+.36*rim);
          }else if(kind==2){
            gl_FragColor=vec4(color*(.55+.39*light+.4*rim+.13*wire),.94);
          }else if(kind==3){
            float r=length((grid-vec2(.51,.49))*vec2(2.8,1.));
            float iris=smoothstep(.48,.52,r);
            float shine=1.-smoothstep(.02,.083,length((grid-vec2(.456,.73))*vec2(2.8,1.)));
            gl_FragColor=vec4(color*(.21+.77*iris)+vec3(.47,.74,.96)*shine,.99);
          }else if(kind==4){
            gl_FragColor=vec4(color*(.6+.4*light+.37*wire+.51*rim),(.16+.44*rim+.14*wire)*(1.-.92*smoothstep(6.08,6.27,p.y)*smoothstep(.46,.58,p.z)));
          }else if(kind==6){
            gl_FragColor=vec4(mix(color,vec3(.38,.97,.59),nasal),(.018+.13*rim+.048*wire)*(1.+2.*nasal));
          }else if(kind==5){
            float enamel=smoothstep(1.1,1.5,p.z);
            gl_FragColor=vec4(color*(.46+.38*light+.14*wire+.34*rim),.018+.37*pow(enamel,3.));
          }else if(skin){
            float fade=smoothstep(5.55,6.04,p.y);
            float feature=smoothstep(1.25,1.48,p.z)*smoothstep(6.76,7.,p.y);
            float a=(.016+wire*(.084+.11*light)+.98*rim+.088*light*light+feature*.042)*fade;
            float beard=smoothstep(.048,.07,shape[5])*smoothstep(.68,.98,p.z)*(1.-smoothstep(6.46,6.52,p.y-.18*abs(p.x)));
            float stubble=fract(sin(dot(floor(p*142.),vec3(13.12,62.1,17.43)))*6734.7);
            a+=beard*(.024+.13*stubble)*smoothstep(5.99,6.22,p.y);
            gl_FragColor=vec4(color*(.44+.42*wire+.36*light+.5*rim)+vec3(.16,.22,.23)*rim,a);
          }else{
            gl_FragColor=vec4(color*(.46+.53*light+.52*rim+.16*wire)+vec3(.55,.38,.31)*(rim+.21*wire+.28*pow(light,6.)),.94);
          }
        }`,
    });
    const mesh = new T.Mesh(geometry, mat);
    mesh.renderOrder = skin ? 2 : kind >= 4 ? 1.25 : 1;
    head.add(mesh);
    return mesh;
  }

  const [points, faces] = await (await fetch("./head.json")).json();
  for (const point of points) {
    const [x, y, z] = point;
    if (z < 1.12) continue;
    const relief = Math.exp(-((x * x) / 0.012 + (y - 7.085) ** 2 / 0.067));
    point[2] += 0.062 * relief;
    point[0] *= 1 - 0.049 * Math.exp(-(((y - 6.39) / 0.24) ** 2));
  }
  const geometry = new T.BufferGeometry(),
    positions = [],
    normals = [],
    uv = [],
    index = [];
  const base = new T.BufferGeometry();
  base.setAttribute("position", new T.Float32BufferAttribute(points.flat(), 3));
  base.setIndex(faces.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]));
  base.computeVertexNormals();
  const weights = [];
  for (const face of faces) {
    const i = positions.length / 3;
    for (const id of face) {
      const [x, y, z] = points[id];
      positions.push(x, y, z);
      normals.push(
        ...base.attributes.normal.array.subarray(id * 3, id * 3 + 3),
      );
      weights.push(
        Math.max(0, Math.min(1, (6.635 - y) * 25)) *
          Math.min(1, Math.max(0, (z - 0.55) * 1.25)),
      );
    }
    uv.push(0, 0, 1, 0, 1, 1, 0, 1);
    index.push(i, i + 1, i + 2, i, i + 2, i + 3);
  }
  for (const [name, data, size] of [
    ["position", positions, 3],
    ["normal", normals, 3],
    ["uv", uv, 2],
  ])
    geometry.setAttribute(name, new T.Float32BufferAttribute(data, size));
  geometry.setIndex(index);
  const skin = surface(geometry, [0.2, 0.54, 0.97], [1, 1], true);
  // Keep only the nearest facial surface, without occluding the tract.
  const mask = new T.Mesh(geometry, skin.material.clone());
  mask.material.uniforms.shape = shape;
  mask.material.uniforms.features = features;
  mask.material.colorWrite = false;
  mask.material.depthWrite = true;
  mask.renderOrder = 1.5;
  head.add(mask);
  const { articulate, exterior, hairStyle } = sculpt(T, surface);
  let zoom,
    yaw,
    pitch,
    panX,
    panY,
    dirty = true;
  function reset() {
    zoom = 1;
    panX = panY = 0;
    yaw = 0.968;
    pitch = -0.048;
    if (!skin.visible) {
      zoom = 1.78;
      yaw = 1.49;
      pitch = 0;
    }
    dirty = true;
  }
  reset();
  function magnify(f) {
    zoom = Math.min(5, Math.max(0.6, zoom * f));
    dirty = true;
  }
  const pointers = new Map();
  const distance = () => {
    const [a, b] = pointers.values();
    return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
  };
  canvas.oncontextmenu = (e) => e.preventDefault();
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, e);
  };
  canvas.onlostpointercapture = (e) => pointers.delete(e.pointerId);
  canvas.onpointermove = (e) => {
    const last = pointers.get(e.pointerId);
    if (!last) return;
    const gap = pointers.size === 2 ? distance() : 0;
    pointers.set(e.pointerId, e);
    if (gap || e.shiftKey || e.buttons === 2) {
      if (gap) magnify(distance() / gap);
      const scale = (camera.top * (gap ? 1 : 2)) / canvas.clientHeight;
      panX += (e.clientX - last.clientX) * scale;
      panY -= (e.clientY - last.clientY) * scale;
    } else {
      yaw += (e.clientX - last.clientX) * 0.009;
      pitch = Math.min(
        1.57,
        Math.max(-1.57, pitch + (e.clientY - last.clientY) * 0.009),
      );
    }
    dirty = true;
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    magnify(Math.exp(-e.deltaY * 0.002));
  };
  canvas.ondblclick = reset;
  document.querySelector("#plus").onclick = () => magnify(1.25);
  document.querySelector("#minus").onclick = () => magnify(0.8);
  document.querySelector("#reset").onclick = reset;
  document.querySelector("#layers").onclick = (e) => {
    mask.visible = skin.visible = !skin.visible;
    for (const mesh of exterior)
      mesh.visible = skin.visible && !mesh.userData.hidden;
    e.currentTarget.setAttribute("aria-pressed", !skin.visible);
    reset();
    dirty = true;
  };
  new ResizeObserver(() => (dirty = true)).observe(canvas);
  let lastProfile;
  let previous = [];
  let current = -1;
  return (profile, index = 0) => {
    if (index !== current) {
      current = index;
      const design = identity(index);
      shape.value.set(design.shape);
      features.value = [design.tilt ?? 0, design.cheek ?? 0];
      const rgb = design.light;
      if (rgb)
        hairLight.value
          .set(rgb >> 16, (rgb >> 8) & 255, rgb & 255)
          .multiplyScalar(1 / 255);
      else hairLight.value.set(0.14, 0.45, 0.83);
      hairStyle(design.hair, skin.visible);
      dirty = true;
    }
    if (lastProfile !== profile) {
      lastProfile = profile;
      const a = profile || [
        0.22, 0.28, 0.31, 0.31, 0.34, 0.36, 0.37, 0.34, 0.32, 0.31, 0.28, 0.27,
        0.26, 0.26, 0.37, 0.46,
      ];
      if (
        previous.length !== 16 ||
        a.some((v, i) => Math.abs(previous[i] - v) > 0.001)
      ) {
        previous = a;
        const { jaw, protrude, width } = articulate(a);
        const attr = geometry.attributes.position;
        for (let i = 0; i < weights.length; i++) {
          const j = i * 3,
            x = positions[j],
            y = positions[j + 1],
            z = positions[j + 2];
          if (z < 0.55 || y > 6.85) continue;
          const lips =
            Math.exp(-((x / 0.305) ** 4) - ((y - 6.62) / 0.133) ** 2) *
            Math.max(0, Math.min(1, (z - 1.22) * 4));
          attr.setXYZ(
            i,
            x * (1 + (width / 0.272 - 1) * lips),
            y - weights[i] * jaw,
            z + lips * protrude - jaw * weights[i] * 0.16,
          );
        }
        attr.needsUpdate = true;
        dirty = true;
      }
    }
    if (!dirty) return;
    dirty = false;
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (renderer.getPixelRatio() !== Math.min(devicePixelRatio, 2))
      renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    if (
      renderer.domElement.width !== Math.floor(w * renderer.getPixelRatio()) ||
      renderer.domElement.height !== Math.floor(h * renderer.getPixelRatio())
    )
      renderer.setSize(w, h, false);
    const r =
      Math.max(1.68 + Math.max(0, shape.value[1] - 1) * 1.5, (1.435 * h) / w) /
      zoom;
    Object.assign(camera, {
      top: r,
      bottom: -r,
      left: (-r * w) / h,
      right: (r * w) / h,
    });
    camera.updateProjectionMatrix();
    const focus = Math.max(0, Math.min(1, (zoom - 1) / 1.5));
    head.rotation.set(pitch, yaw, 0, "XYZ");
    head.position
      .set(
        0,
        skin.visible ? -7.035 + 0.53 * focus : -6.38,
        skin.visible ? -0.45 - 0.69 * focus : -1.013,
      )
      .applyEuler(head.rotation);
    head.position.x += panX;
    head.position.y += panY;
    renderer.render(scene, camera);
  };
}
