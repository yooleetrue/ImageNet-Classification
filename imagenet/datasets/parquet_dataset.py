import bisect
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_transform(train=True, image_size=224):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class ImageNetParquetDataset(Dataset):
    def __init__(self, root, train=True, image_size=224):
        self.files = sorted(Path(root).glob("*.parquet"))
        if not self.files:
            raise FileNotFoundError(root)

        self.transform = build_transform(train, image_size)
        self.groups = []
        self.ends = []
        total = 0

        for path in self.files:
            pf = pq.ParquetFile(path)
            for group in range(pf.metadata.num_row_groups):
                n = pf.metadata.row_group(group).num_rows
                self.groups.append((str(path), group, total))
                total += n
                self.ends.append(total)

        self.total = total
        self.cached_group = None
        self.cached_rows = None

        print(
            f"Dataset: {len(self.files)} files, "
            f"{len(self.groups)} row groups, "
            f"{total} images", flush=True
        )

    def __len__(self):
        return self.total

    def __getstate__(self):
        state = self.__dict__.copy()
        state["cached_group"] = None
        state["cached_rows"] = None
        return state

    def __getitem__(self, index):
        if not 0 <= index < self.total:
            raise IndexError(index)

        g = bisect.bisect_right(self.ends, index)
        path, group, start = self.groups[g]
        key = (path, group)

        if key != self.cached_group:
            pf = pq.ParquetFile(path)
            table = pf.read_row_group(
                group, columns=["image", "label"]
            )
            self.cached_rows = table.to_pylist()
            self.cached_group = key

        row = self.cached_rows[index - start]
        raw = row["image"]["bytes"]

        if raw is None:
            raise ValueError(f"Missing image bytes: {index}")

        with Image.open(io.BytesIO(raw)) as img:
            image = self.transform(img.convert("RGB"))

        label = int(row["label"])
        return image, label
