// The scene editor: put objects of the catalogue into a scene, drop them, save it.
import * as api from "./api.js";

const $ = id => document.getElementById(id);

export class Editor {
  /** page: {act, say, robot(), onSaved(id), onDeleted()} */
  constructor(view, page) {
    Object.assign(this, { view, page, items: [], things: [], chosen: -1, mode: "translate", id: null, changed: false });
    $("mode").onclick = () => this.setMode(this.mode === "translate" ? "rotate" : "translate");
    $("remove").onclick = () => this.remove();
    $("copy").onclick = () => page.act($("copy"), () => this.copy());
    $("drop").onclick = () => page.act($("drop"), () => this.drop());
    $("save").onclick = () => page.act($("save"), () => this.save(this.id));
    $("save-new").onclick = () => page.act($("save-new"), () => this.save(null));
    $("fresh").onclick = () => { if (this.mayLeave()) page.act($("fresh"), () => this.open()); };
    $("delete-scene").onclick = () => page.act($("delete-scene"), () => this.erase());
    document.addEventListener("keydown", event => {
      if ($("build").hidden || /^(INPUT|SELECT)$/.test(event.target.tagName)) return;
      if (event.key === "Delete" || event.key === "Backspace") this.remove();
      else if (event.key.toLowerCase() === "r") this.setMode("rotate");
      else if (event.key.toLowerCase() === "m") this.setMode("translate");
      else return;
      event.preventDefault();
    });
  }

  /** Reads the folder of objects again, so new files appear without a restart. */
  async loadCatalogue() {
    const { objects, problems } = await api.objects();
    this.catalogue = new Map(objects.map(o => [o.id, o]));
    $("catalogue").replaceChildren(...objects.map(o => {
      const b = document.createElement("button");
      b.append(dot(o.color), o.name);
      b.onclick = () => this.page.act(b, () => this.add(o));
      return b;
    }));
    $("problems").textContent = Object.values(problems).join("; ");
    return this.catalogue;
  }

  /** scene: one that was saved, or nothing for an empty one. */
  async open(scene) {
    this.id = scene?.id ?? null;
    $("scene-name").value = scene?.name ?? "";
    this.items = structuredClone(scene?.items ?? []);
    this.view.startEditing(this.page.robot().reach, thing => this.choose(this.things.indexOf(thing)), () => this.moved());
    await this.loadCatalogue();
    await this.redraw(-1);
    this.changed = false;
  }

  close() { this.view.stopEditing(); }

  mayLeave() { return !this.changed || confirm("The scene has changes that are not saved. Leave them?"); }

  async redraw(chosen) {
    this.view.hold(null);
    this.things = await this.view.setItems(this.items, this.catalogue);
    this.choose(chosen);
  }

  choose(index) {
    this.chosen = index;
    this.view.hold(this.things[index], this.mode);
    for (const id of ["copy", "remove", "mode"]) $(id).disabled = index < 0;
    this.list();
  }

  list() {
    $("items").replaceChildren(...this.items.map((item, i) => {
      const { name, color } = this.catalogue.get(item.object), li = document.createElement("li"), b = document.createElement("button");
      const place = document.createElement("small");
      place.textContent = item.position.map(v => v.toFixed(2)).join("  ") + " m";
      b.append(dot(color), name, place);
      b.setAttribute("aria-pressed", i === this.chosen);
      b.onclick = () => this.choose(i);
      li.append(b);
      return li;
    }));
    $("nothing").hidden = this.items.length > 0;
    $("save-new").hidden = $("delete-scene").hidden = !this.id;
  }

  setMode(mode) {
    this.mode = mode;
    $("mode").textContent = mode === "translate" ? "Turn" : "Move";
    if (this.chosen >= 0) this.view.hold(this.things[this.chosen], mode);
  }

  moved() {
    const thing = this.things[this.chosen];
    Object.assign(this.items[this.chosen], { position: thing.position.toArray(), turn: thing.quaternion.toArray() });
    this.changed = true;
    this.list();
  }

  /** A new object stands in front of the robot, above whatever is there already. */
  async add(about, like) {
    const reach = this.page.robot().reach, [x, y] = like ? [like.position[0], like.position[1] + 2 * width(about) + 0.02] : [0.65 * reach, 0];
    const near = this.items.filter(i => Math.hypot(i.position[0] - x, i.position[1] - y) < width(about) + width(this.catalogue.get(i.object)));
    const top = Math.max(0, ...near.map(i => i.position[2] + height(this.catalogue.get(i.object)) + 0.05));
    this.items.push({ object: about.id, position: [x, y, top], turn: like?.turn.slice() ?? [0, 0, 0, 1] });
    this.changed = true;
    await this.redraw(this.items.length - 1);
  }

  async copy() {
    const item = this.items[this.chosen];
    if (item) await this.add(this.catalogue.get(item.object), item);
  }

  remove() {
    if (this.chosen < 0) return;
    this.items.splice(this.chosen, 1);
    this.changed = true;
    this.page.act($("remove"), () => this.redraw(-1)).then(() => this.choose(this.chosen));
  }

  /** The server simulates the fall; the page moves everything to where it ended. */
  async drop() {
    const { items } = await api.drop(this.items);
    const from = this.things.map(t => [t.position.clone(), t.quaternion.clone()]), begin = performance.now();
    this.items = items;
    this.changed = true;
    await new Promise(done => {
      const step = now => {
        const share = Math.min((now - begin) / 400, 1), eased = share * share;
        this.things.forEach((thing, i) => {
          thing.position.fromArray(items[i].position);
          thing.position.lerpVectors(from[i][0], thing.position.clone(), eased);
          thing.quaternion.fromArray(items[i].turn);
          thing.quaternion.slerpQuaternions(from[i][1], thing.quaternion.clone(), eased);
        });
        if (share < 1) requestAnimationFrame(step); else done();
      };
      requestAnimationFrame(step);
    });
    this.choose(this.chosen);
  }

  async save(id) {
    const name = $("scene-name").value.trim();
    if (!name) { $("scene-name").focus(); throw new Error("Give the scene a name first."); }
    const scene = await api.saveScene({ name, items: this.items }, id);
    this.id = scene.id;
    this.changed = false;
    await this.page.onSaved(scene.id);
    this.list();
    this.page.say(`Saved. Choose “${scene.name}” as the scene to plan in it.`);
  }

  async erase() {
    if (!confirm(`Delete the scene “${$("scene-name").value}”? This cannot be undone.`)) return;
    await api.deleteScene(this.id);
    await this.page.onDeleted();
    await this.open();
  }
}

const height = about => Math.max(...about.boxes.map(b => b.centre[2] + b.size[2] / 2));
const width = about => Math.max(...about.boxes.map(b => Math.hypot(Math.abs(b.centre[0]) + b.size[0] / 2, Math.abs(b.centre[1]) + b.size[1] / 2)));

function dot(color) {
  const mark = document.createElement("span");
  mark.className = "dot";
  mark.style.background = color;
  return mark;
}
