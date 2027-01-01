// The only file that knows the addresses of the server.
async function call(method, path, body) {
  const response = await fetch(`/api${path}`, {
    method, headers: body && { "Content-Type": "application/json" }, body: body && JSON.stringify(body),
  });
  if (response.status === 204) return null;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(d => `${d.loc.at(-1)}: ${d.msg}`).join("; ") : data.detail;
    throw new Error(detail || `The server answered ${response.status}`);
  }
  return data;
}
const get = path => call("GET", path);

export const robots = () => get("/robots");
export const robot = name => get(`/robots/${name}`);
export const methods = name => get(`/robots/${name}/methods`);
export const scenes = () => get("/scenes");
export const boxes = (robot, scene, seed) => get(`/robots/${robot}/scenes/${scene}?seed=${seed}`);
export const randomTask = body => call("POST", "/tasks", body);
export const plan = body => call("POST", "/plans", body);
export const runs = () => get("/runs");
export const train = body => call("POST", "/runs", body);
export const preview = (id, body) => call("POST", `/runs/${id}/preview`, body);
export const cancel = id => call("POST", `/runs/${id}/cancel`);

export const objects = () => get("/objects");
export const drop = items => call("POST", "/scenes/drop", { items });
export const ownScenes = () => get("/scenes/custom");
export const saveScene = (scene, id) => id ? call("PUT", `/scenes/custom/${id}`, scene) : call("POST", "/scenes/custom", scene);
export const deleteScene = id => call("DELETE", `/scenes/custom/${id}`);

/** Calls onMessage for every change of a run until it ends. Returns a function that stops listening. */
export function watch(id, onMessage) {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/runs/${id}/live`);
  socket.onmessage = event => onMessage(JSON.parse(event.data));
  return () => { socket.onmessage = null; socket.close(); };
}
