import { ensemble } from "./ensemble.js";
// Original character designs, ordered like the bank and physical selectors.
// Shape coefficients control breadth, length, mandibular flare, bridge,
// supraorbital ridge and chin projection in the shared deformation shader.
const designs = [
  ["pony", 1, 1, 0, 0, 0, 0], // Avela
  ["sweep", 1.07, 1.045, 0.19, 0.065, 0.045, 0.05], // Corven
  ["coil", 1.095, 0.982, 0.26, 0.018, 0.05, 0.081], // Rasko
  ["bob", 0.982, 0.976, -0.05, 0.012, -0.01, 0.01], // Mireli
  ["bun", 1.03, 0.98, -0.093, -0.045, 0.008, -0.022], // Veyra
  ["crop", 1.04, 1.055, 0.28, 0.085, 0.06, 0.076], // Tavren
  ["pixie", 0.968, 1.025, 0.043, 0.03, 0.02, 0.04], // Ordan
  ["wave", 1.038, 1.012, -0.035, -0.018, 0, 0.024], // Liora
  ["wave", 0.98, 1, -0.06, 0.024, 0, 0.01],
  ["bob", 1.04, 1.02, 0.02, -0.04, 0, 0.01],
  ["sweep", 1.05, 1.026, 0.23, 0.052, 0.066, 0.032],
  ["crop", 1.13, 1.019, 0.25, 0.046, 0.065, 0.066],
  ["shaved", 1.136, 1.047, 0.33, 0.062, 0.071, 0.092],
  ["pony", 0.958, 0.945, -0.105, -0.057, -0.005, -0.042],
  ["bun", 1.056, 1.04, 0.008, 0.02, 0.016, 0.038],
  ["pixie", 0.945, 0.982, -0.08, -0.023, 0.008, -0.013],
  ["coil", 1.046, 1.007, 0.046, 0.004, 0, -0.03],
  ["shaved", 1.048, 1.061, 0.132, 0.082, 0.04, 0.035],
  ["sweep", 0.981, 1.03, 0.018, 0.024, 0.02, 0.012],
  ["wave", 1.078, 0.99, 0.108, 0.056, 0.01, 0.06],
];
export function identity(index) {
  if (index >= designs.length) return ensemble[index - designs.length];
  const [hair, ...shape] = designs[index];
  return { hair, shape };
}
export const morph = `
uniform float shape[6];
uniform vec2 features;
vec3 sculptFace(vec3 p){
  float front=smoothstep(.78,1.42,p.z);
  float jaw=exp(-pow(abs((p.y-6.41)/.36),2.))*smoothstep(.45,1.04,p.z);
  float bridge=exp(-pow(abs(p.x/.118),2.)-pow(abs((p.y-7.07)/.27),2.));
  float brow=exp(-pow(abs((p.y-7.458)/.116),2.)-pow(abs(p.x/.54),4.));
  float chin=exp(-pow(abs((p.y-6.238)/.177),2.));
  float orbit=exp(-pow(abs((p.y-7.27)/.235),2.))*front;
  p.y+=features.x*orbit*clamp((abs(p.x)-.315)*3.4,-1.,1.);
  float cheek=exp(-pow(abs((p.y-6.97)/.22),2.))*smoothstep(.13,.51,abs(p.x))*front;
  p.x*=1.+features.y*cheek;
  p.z+=features.y*cheek;
  p.x*=shape[0]+shape[2]*(jaw*smoothstep(.23,.46,abs(p.x))+.49*(1.-smoothstep(5.97,6.42,p.y)));
  p.y-=shape[4]*smoothstep(1.2,1.39,p.z)*exp(-pow(abs((p.y-7.35)/.255),2.))*(p.y-7.26)*3.;
  p.y=7.25+(p.y-7.25)*shape[1]-shape[4]*brow*.64*front;
  p.z+=front*(shape[3]*bridge+shape[4]*brow+shape[5]*chin);
  return p;
}`;
