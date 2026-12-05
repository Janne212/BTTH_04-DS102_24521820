import argparse
import math
import shutil
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
IMG_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def copy_images(image_paths, labels, output_path: Path):
    """Sao chép ảnh vào output_path/<label>/<tên file>."""
    for image_path, label in zip(image_paths, labels):
        destination = output_path / label / image_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, destination)


def split_data(
    raw_path: Path,
    train_path: Path,
    test_path: Path,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
):
    raw_path = raw_path.resolve()
    train_path = train_path.resolve()
    test_path = test_path.resolve()

    # --- Kiểm tra tham số đầu vào ---
    if not 0 < test_size < 1:
        raise ValueError(f"test_size phải nằm trong khoảng (0, 1), nhận được: {test_size}")

    if not raw_path.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu raw: {raw_path}")

    if len({raw_path, train_path, test_path}) < 3:
        raise ValueError("Thư mục raw, train, test phải là 3 thư mục khác nhau.")

    # Kiểm tra thư mục đầu ra (chưa tạo, chỉ kiểm tra)
    for output_path in (train_path, test_path):
        if raw_path in output_path.parents:
            raise ValueError(
                f"Thư mục đầu ra không được nằm bên trong thư mục raw: {output_path}"
            )
        if output_path.exists() and not output_path.is_dir():
            raise NotADirectoryError(f"Đường dẫn không phải là thư mục: {output_path}")
        # Tránh data leakage: không ghi đè/trộn với dữ liệu của lần chia trước
        if output_path.exists() and any(output_path.iterdir()):
            raise FileExistsError(
                f"Thư mục {output_path} đã có dữ liệu. "
                "Hãy xóa thủ công trước khi chia lại để tránh trùng ảnh giữa train và test."
            )

    # --- Đọc dữ liệu ---
    class_dirs = sorted(
        (path for path in raw_path.iterdir() if path.is_dir()),
        key=lambda path: path.name.casefold(),
    )
    if not class_dirs:
        raise ValueError(f"Không tồn tại thư mục con trong dữ liệu raw: {raw_path}")

    # Chuyển dữ liệu từ cấu trúc thư mục thành danh sách để đưa vào train_test_split
    image_paths = []
    labels = []
    for class_dir in class_dirs:
        class_images = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS
        )
        image_paths.extend(class_images)
        labels.extend([class_dir.name] * len(class_images))

    # --- Kiểm tra dữ liệu trước khi chia stratify ---
    if not image_paths:
        raise ValueError(f"Không tìm thấy ảnh hợp lệ trong: {raw_path}")

    class_counts = Counter(labels)
    too_small = [name for name, n in class_counts.items() if n < 2]
    if too_small:
        raise ValueError(
            f"Các lớp có dưới 2 ảnh, không thể chia stratify: {too_small}"
        )

    n_classes = len(class_counts)
    n_test = math.ceil(test_size * len(image_paths))
    n_train = len(image_paths) - n_test
    if n_test < n_classes or n_train < n_classes:
        raise ValueError(
            f"Số mẫu quá ít để chia stratify: tổng={len(image_paths)}, "
            f"số lớp={n_classes}, dự kiến train={n_train}, test={n_test}."
        )

    # --- Chia dữ liệu train-test ---
    train_images, test_images, train_labels, test_labels = train_test_split(
        image_paths,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    # --- Tạo thư mục đầu ra và sao chép ảnh ---
    for output_path in (train_path, test_path):
        output_path.mkdir(parents=True, exist_ok=True)

    copy_images(train_images, train_labels, train_path)
    copy_images(test_images, test_labels, test_path)

    # --- Thống kê số lượng ảnh trong các tập train và test ---
    train_counts = Counter(train_labels)
    test_counts = Counter(test_labels)
    print(f"Split complete: train={len(train_images)}, test={len(test_images)}")
    for class_dir in class_dirs:
        name = class_dir.name
        print(f"{name}: train={train_counts[name]}, test={test_counts[name]}")


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    parser = argparse.ArgumentParser(
        description="Chia dữ liệu thô thành train-test với cấu trúc thư mục tương ứng"
    )
    parser.add_argument("--raw-dir", type=Path, default=data_dir / "raw")
    parser.add_argument("--train-dir", type=Path, default=data_dir / "train")
    parser.add_argument("--test-dir", type=Path, default=data_dir / "test")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)

    args = parser.parse_args()

    split_data(
        raw_path=args.raw_dir,
        train_path=args.train_dir,
        test_path=args.test_dir,
        test_size=args.test_size,
        random_state=args.seed,
    )