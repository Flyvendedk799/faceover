from pathlib import Path

from core.db.repository import FaceRepository


def test_multiple_yolo_classes_can_map_to_same_custom_name(tmp_path: Path):
    """Multiple YOLO classes can map to the same custom name (e.g. cup AND bottle → Coca-Cola Can)."""
    db_path = tmp_path / "faces.db"
    repo = FaceRepository(db_path)
    try:
        repo.save_known_object("cup", "Pepsi can")
        repo.save_known_object("cell phone", "Pepsi can")
        repo.save_known_object("bottle", "Coca-Cola can")

        known = repo.get_all_known_objects()
        assert ("cup", "Pepsi can") in known
        assert ("bottle", "Coca-Cola can") in known
        # cell phone → Pepsi can should also be included now
        assert ("cell phone", "Pepsi can") in known
    finally:
        repo.close()


def test_same_yolo_class_keeps_only_latest(tmp_path: Path):
    """If the same YOLO class has multiple custom names, only the strongest is kept."""
    db_path = tmp_path / "faces.db"
    repo = FaceRepository(db_path)
    try:
        repo.save_known_object("cup", "Old Name")
        repo.save_known_object("cup", "New Name")

        known = repo.get_all_known_objects()
        yolo_labels = [yolo for yolo, _ in known]
        # Only one entry for 'cup'
        assert yolo_labels.count("cup") == 1
    finally:
        repo.close()
