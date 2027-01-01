// The 3D view: robots, boxes, goal and hand paths. Metres, Z up, like in the URDF.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import URDFLoader from "urdf-loader";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const PLAIN = 0xb9bec6;

export class View {
  constructor(element, onGoal) {
    this.element = element;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    element.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x1d2024);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x50555c, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 2);
    sun.position.set(2, -3, 5);
    this.scene.add(sun);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
    this.orbit = new OrbitControls(this.camera, this.renderer.domElement);
    this.boxes = new THREE.Group();
    this.shown = new THREE.Group();
    this.goal = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), new THREE.MeshStandardMaterial({ color: 0xffd23c }));
    this.scene.add(this.boxes, this.shown, this.goal);
    this.handle = new TransformControls(this.camera, this.renderer.domElement);
    this.handle.size = 0.6;
    this.handle.attach(this.goal);
    this.handle.addEventListener("dragging-changed", event => {
      this.orbit.enabled = !event.value;
      if (event.value) return;
      if (this.editing) this.editing.onChange(); else onGoal(this.goal.position.toArray());
    });
    this.scene.add(this.handle.getHelper());
    new ResizeObserver(() => this.resize()).observe(element);
    this.resize();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.element;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render() {
    this.orbit.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Loads the robot with all its meshes. Later copies share their geometry. */
  async load(name, reach) {
    const manager = new THREE.LoadingManager();
    const ready = new Promise(resolve => { manager.onLoad = resolve; });
    const loader = new URDFLoader(manager);
    loader.loadMeshCb = (path, _manager, _material, done) => {
      const mesh = geometry => new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: PLAIN, roughness: 0.55 }));
      if (/\.stl$/i.test(path)) new STLLoader(manager).load(path, g => done(mesh(g)), undefined, e => done(null, e));
      else new OBJLoader(manager).load(path, group => {
        group.traverse(part => { if (part.isMesh) part.material = mesh(part.geometry).material; });
        done(group);
      }, undefined, e => done(null, e));
    };
    const robot = await loader.loadAsync(`/robots/${name}/robot.urdf`);
    await ready;
    this.model = robot;
    this.goal.scale.setScalar(0.02 * reach);   // the real size of the tolerance
    this.grid?.removeFromParent();
    this.grid = new THREE.GridHelper(4 * reach, 16, 0x4a4f57, 0x33373d);
    this.grid.rotation.x = Math.PI / 2;
    this.scene.add(this.grid);
    this.camera.position.set(1.9 * reach, -2.5 * reach, 1.8 * reach);
    this.orbit.target.set(0, 0, 0.45 * reach);
  }

  setBoxes(boxes) {
    this.itemTurn = (this.itemTurn ?? 0) + 1;
    this.boxes.clear();
    for (const { centre, size, turn } of boxes) {
      const geometry = new THREE.BoxGeometry(...size);
      const box = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0x8a7f72, transparent: true, opacity: 0.55 }));
      box.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry), new THREE.LineBasicMaterial({ color: 0xcfc4b4 })));
      box.position.set(...centre);
      box.quaternion.set(...turn);
      this.boxes.add(box);
    }
  }

  /** Loads the picture of an object once: its mesh, or its boxes. */
  async thing(about) {
    this.things ??= new Map();
    if (!this.things.has(about.id)) this.things.set(about.id, this.makeThing(about).catch(error => { this.things.delete(about.id); throw error; }));
    return (await this.things.get(about.id)).clone();
  }

  async makeThing({ color, boxes, mesh, scale, shift }) {
    const material = () => new THREE.MeshStandardMaterial({ color, roughness: 0.7, side: THREE.DoubleSide });
    const group = new THREE.Group();
    if (!mesh) {
      for (const { centre, size } of boxes) {
        const part = new THREE.Mesh(new THREE.BoxGeometry(...size), material());
        part.position.set(...centre);
        group.add(part);
      }
      return group;
    }
    const url = `/objects/${encodeURIComponent(mesh)}`;
    const model = /\.stl$/i.test(mesh) ? new THREE.Mesh(await new STLLoader().loadAsync(url)) : await new OBJLoader().loadAsync(url);
    model.traverse(part => { if (part.isMesh) part.material = material(); });
    model.scale.setScalar(scale);
    model.position.set(...shift);
    group.add(model);
    return group;
  }

  /** Objects of an own scene instead of bare boxes; items: [{object, position, turn}]. */
  async setItems(items, catalogue) {
    const turn = this.itemTurn = (this.itemTurn ?? 0) + 1;
    const made = await Promise.all(items.map(item => this.thing(catalogue.get(item.object))));
    if (turn !== this.itemTurn) return [];
    this.boxes.clear();
    made.forEach((thing, i) => {
      thing.position.set(...items[i].position);
      thing.quaternion.set(...items[i].turn);
      this.boxes.add(thing);
    });
    return made;
  }

  /** Editing: the handle holds an object, the goal and the paths are hidden. */
  startEditing(reach, onPick, onChange) {
    this.stopEditing();
    this.goal.visible = false;
    this.ring = new THREE.Mesh(new THREE.RingGeometry(reach * 0.995, reach * 1.005, 96), new THREE.MeshBasicMaterial({ color: 0x338ced, side: THREE.DoubleSide }));
    this.ring.position.z = 0.002;
    this.scene.add(this.ring);
    this.handle.detach();
    this.editing = { onChange };
    let down = null;
    const canvas = this.renderer.domElement;
    const press = event => { down = [event.clientX, event.clientY]; };
    const release = event => {
      // A click, not the end of turning the view or of moving an object.
      if (!down || Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 4 || this.handle.dragging || this.handle.axis) return;
      const box = canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
      ray.setFromCamera(new THREE.Vector2((event.clientX - box.left) / box.width * 2 - 1, 1 - (event.clientY - box.top) / box.height * 2), this.camera);
      let hit = ray.intersectObjects(this.boxes.children, true)[0]?.object;
      while (hit && hit.parent !== this.boxes) hit = hit.parent;
      onPick(hit ?? null);
    };
    canvas.addEventListener("pointerdown", press);
    canvas.addEventListener("pointerup", release);
    this.editing.stop = () => { canvas.removeEventListener("pointerdown", press); canvas.removeEventListener("pointerup", release); };
  }

  hold(thing, mode = "translate") {
    if (!thing) return this.handle.detach();
    this.handle.attach(thing);
    this.handle.setMode(mode);
  }

  stopEditing() {
    if (!this.editing) return;
    this.editing.stop();
    this.editing = null;
    this.ring.removeFromParent();
    this.handle.setMode("translate");
    this.handle.attach(this.goal);
    this.goal.visible = true;
  }

  setGoal(point) { this.goal.position.set(...point); }

  /** One robot per entry: {color, handPath}. Without a colour it is the plain robot of the start pose. */
  show(entries) {
    this.shown.clear();
    this.robots = entries.map(({ color, handPath }) => {
      const robot = this.model.clone();
      robot.traverse(part => {
        if (!part.isMesh) return;
        part.material = part.material.clone();
        if (color) part.material.color.set(color);
        if (entries.length > 1) Object.assign(part.material, { transparent: true, opacity: 0.6 });
      });
      this.shown.add(robot);
      if (handPath) {
        const line = new THREE.BufferGeometry().setFromPoints(handPath.map(p => new THREE.Vector3(...p)));
        this.shown.add(new THREE.Line(line, new THREE.LineBasicMaterial({ color })));
      }
      return robot;
    });
  }

  pose(index, joints, angles) {
    joints.forEach((joint, i) => this.robots[index]?.setJointValue(joint, angles[i]));
  }
}
