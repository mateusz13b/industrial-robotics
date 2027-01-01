"""The scene editor: the catalogue of objects, dropping them, and the scenes people built."""
from fastapi import APIRouter, status

from ... import objects
from ..dependencies import Database, Id
from ..schemas import Catalogue, Layout, SceneIn, SceneOut

router = APIRouter(tags=["editor"])


@router.get("/objects")
def catalogue() -> Catalogue:
    """Every YAML file in the folder objects/, read again when it changes."""
    things, problems = objects.catalogue()
    return {"problems": problems, "objects": [
        vars(t) | {"boxes": [{"centre": c, "size": s} for c, s in t.boxes]} for t in things]}


@router.post("/scenes/drop")
def drop(layout: Layout) -> Layout:
    """Let the objects fall until they lie still. Nothing is stored."""
    return {"items": objects.drop([item.model_dump() for item in layout.items])}


@router.get("/scenes/custom")
def many(store: Database) -> list[SceneOut]:
    return store.scenes()


@router.post("/scenes/custom", status_code=status.HTTP_201_CREATED)
def create(scene: SceneIn, store: Database) -> SceneOut:
    """Plans and tasks call the new scene custom_<id>."""
    return _save(scene, store)


@router.put("/scenes/custom/{id}")
def replace(id: Id, scene: SceneIn, store: Database) -> SceneOut:
    return _save(scene, store, id)


@router.delete("/scenes/custom/{id}", status_code=status.HTTP_204_NO_CONTENT)
def delete(id: Id, store: Database) -> None:
    store.delete_scene(id)


def _save(scene, store, id=None):
    items = [item.model_dump() for item in scene.items]
    objects.place(items)  # refuses unknown objects and scenes that are too large
    return store.save_scene(scene.name, items, id)
