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
      if (!event.value) onGoal(this.goal.position.toArray());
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
    this.camera.position.set(1.5 * reach, -2 * reach, 1.5 * reach);
    this.orbit.target.set(0, 0, 0.45 * reach);
  }

  setBoxes(boxes) {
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
