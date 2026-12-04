"""Dataset loading, stratified splitting, and augmentation utilities."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import ExperimentConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SkinLesionDataset(Dataset):
    """PyTorch Dataset for loading skin lesion images and integer class labels."""

    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class DatasetManager:
    """Prepares train/val/test DataLoaders and class weights for supported datasets."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.data_dir = Path(config.data_dir)
        self.class_names: List[str] = []

    def get_transforms(self) -> Tuple[transforms.Compose, transforms.Compose]:
        """Return training (augmented) and evaluation image transforms."""
        size = self.config.image_size
        train_transform = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(
                    brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        eval_transform = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        return train_transform, eval_transform

    def build_dataloaders(
        self,
    ) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], torch.Tensor, Dict[str, int]]:
        """Load dataset splits and return DataLoaders, class names, class weights, and split sizes."""
        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.data_dir.resolve()}\n"
                "Please download the dataset and place it in the configured data_dir."
            )

        dataset_type = self.config.dataset_type.lower()
        if dataset_type == "ham10000":
            train_df, val_df, test_df, class_names = self._load_ham10000()
        elif dataset_type == "imagefolder":
            train_df, val_df, test_df, class_names = self._load_imagefolder()
        elif dataset_type == "csv":
            train_df, val_df, test_df, class_names = self._load_csv()
        else:
            raise ValueError(
                f"Unsupported dataset_type '{self.config.dataset_type}'. "
                "Supported types: 'ham10000', 'imagefolder', 'csv'."
            )

        self.class_names = class_names
        train_tf, eval_tf = self.get_transforms()

        train_ds = SkinLesionDataset(
            train_df["path"].tolist(), train_df["label"].tolist(), transform=train_tf
        )
        val_ds = SkinLesionDataset(
            val_df["path"].tolist(), val_df["label"].tolist(), transform=eval_tf
        )
        test_ds = SkinLesionDataset(
            test_df["path"].tolist(), test_df["label"].tolist(), transform=eval_tf
        )

        # Compute balanced class weights from training labels only
        train_labels = np.array(train_df["label"].tolist())
        unique_classes = np.arange(len(class_names))
        weights_np = compute_class_weight(
            class_weight="balanced", classes=unique_classes, y=train_labels
        )
        class_weights = torch.tensor(weights_np, dtype=torch.float32)

        pin_memory = torch.cuda.is_available()
        num_workers = self.config.num_workers
        persistent = num_workers > 0

        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            drop_last=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
        )

        split_sizes = {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
        }
        return train_loader, val_loader, test_loader, class_names, class_weights, split_sizes

    def _index_images(self, root: Path) -> Dict[str, str]:
        """Recursively map image stems (without extension) and filenames to absolute paths."""
        index: Dict[str, str] = {}
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                index[p.stem] = str(p)
                index[p.name] = str(p)
        return index

    def _load_ham10000(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
        """Load HAM10000 using lesion-level stratified splitting to prevent data leakage."""
        csv_candidates = list(self.data_dir.rglob("HAM10000_metadata.csv"))
        if not csv_candidates:
            raise FileNotFoundError(
                f"HAM10000_metadata.csv not found under {self.data_dir.resolve()}"
            )
        df = pd.read_csv(csv_candidates[0])
        img_index = self._index_images(self.data_dir)

        df["path"] = df["image_id"].map(lambda x: img_index.get(str(x), ""))
        df = df[df["path"] != ""].reset_index(drop=True)
        if df.empty:
            raise RuntimeError(
                f"No HAM10000 image files matched image_id entries under {self.data_dir}"
            )

        class_names = sorted(df["dx"].unique().tolist())
        label_map = {name: idx for idx, name in enumerate(class_names)}
        df["label"] = df["dx"].map(label_map).astype(int)

        if "lesion_id" in df.columns:
            train_df, val_df, test_df = self._stratified_group_three_way_split(
                df, label_col="label", group_col="lesion_id"
            )
        else:
            train_df, val_df, test_df = self._stratified_three_way_split(df)

        return train_df, val_df, test_df, class_names

    def _load_imagefolder(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
        """Load datasets organized as class subdirectories (with or without train/test splits)."""
        root = self.data_dir
        # Handle Kaggle zips that wrap train/test inside a single subfolder (e.g., data/train)
        if not self._has_split_dirs(root):
            subdirs = [d for d in root.iterdir() if d.is_dir()]
            if len(subdirs) == 1 and self._has_split_dirs(subdirs[0]):
                root = subdirs[0]

        split_dirs = {d.name.lower(): d for d in root.iterdir() if d.is_dir()}

        if "train" in split_dirs and "test" in split_dirs:
            train_full_df, class_names = self._scan_class_folders(split_dirs["train"])
            test_df, test_classes = self._scan_class_folders(
                split_dirs["test"], expected_classes=class_names
            )
            if "val" in split_dirs or "valid" in split_dirs or "validation" in split_dirs:
                val_key = next(
                    k for k in ("val", "valid", "validation") if k in split_dirs
                )
                val_df, _ = self._scan_class_folders(
                    split_dirs[val_key], expected_classes=class_names
                )
                train_df = train_full_df
            else:
                train_df, val_df = train_test_split(
                    train_full_df,
                    test_size=self.config.val_ratio,
                    stratify=train_full_df["label"],
                    random_state=self.config.seed,
                )
                train_df = train_df.reset_index(drop=True)
                val_df = val_df.reset_index(drop=True)
            return train_df, val_df, test_df, class_names

        # Single folder of class subdirectories
        full_df, class_names = self._scan_class_folders(root)
        train_df, val_df, test_df = self._stratified_three_way_split(full_df)
        return train_df, val_df, test_df, class_names

    def _load_csv(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
        """Generic CSV loader supporting ISIC 2019, PAD-UFES-20, and similar metadata formats."""
        if not self.config.csv_file or not self.config.image_col:
            raise ValueError(
                "For dataset_type='csv', 'csv_file' and 'image_col' must be set in config."
            )
        csv_path = self.data_dir / self.config.csv_file
        if not csv_path.exists():
            matches = list(self.data_dir.rglob(self.config.csv_file))
            if not matches:
                raise FileNotFoundError(f"CSV file '{self.config.csv_file}' not found in {self.data_dir}")
            csv_path = matches[0]

        df = pd.read_csv(csv_path)
        img_index = self._index_images(self.data_dir)

        def resolve_path(val: str) -> str:
            key = str(val).strip()
            if key in img_index:
                return img_index[key]
            stem = Path(key).stem
            return img_index.get(stem, "")

        df["path"] = df[self.config.image_col].map(resolve_path)
        df = df[df["path"] != ""].reset_index(drop=True)

        if self.config.label_col and self.config.label_col in df.columns:
            class_names = sorted(df[self.config.label_col].astype(str).unique().tolist())
            label_map = {name: idx for idx, name in enumerate(class_names)}
            df["label"] = df[self.config.label_col].astype(str).map(label_map).astype(int)
        else:
            # Handle one-hot encoded ground truth CSVs (e.g., ISIC_2019_Training_GroundTruth.csv)
            candidate_cols = [
                c for c in df.columns if c not in {self.config.image_col, "path", "UNK"}
            ]
            numeric_cols = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(df[c])]
            if not numeric_cols:
                raise ValueError("Could not infer class columns from CSV; specify 'label_col'.")
            class_names = numeric_cols
            df["label"] = np.argmax(df[class_names].values, axis=1).astype(int)

        train_df, val_df, test_df = self._stratified_three_way_split(df)
        return train_df, val_df, test_df, class_names

    @staticmethod
    def _has_split_dirs(directory: Path) -> bool:
        names = {d.name.lower() for d in directory.iterdir() if d.is_dir()}
        return "train" in names and "test" in names

    @staticmethod
    def _scan_class_folders(
        folder: Path, expected_classes: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, List[str]]:
        class_dirs = sorted([d for d in folder.iterdir() if d.is_dir()], key=lambda x: x.name)
        if not class_dirs:
            raise RuntimeError(f"No class subdirectories found in {folder}")

        class_names = expected_classes if expected_classes is not None else [d.name for d in class_dirs]
        label_map = {name: idx for idx, name in enumerate(class_names)}

        rows = []
        for class_dir in class_dirs:
            if class_dir.name not in label_map:
                continue
            label_idx = label_map[class_dir.name]
            for img_path in class_dir.rglob("*"):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                    rows.append({"path": str(img_path), "label": label_idx})

        if not rows:
            raise RuntimeError(f"No images found inside class subdirectories of {folder}")
        return pd.DataFrame(rows), class_names

    def _stratified_three_way_split(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split a DataFrame into stratified train, val, and test partitions."""
        holdout_ratio = self.config.val_ratio + self.config.test_ratio
        train_df, temp_df = train_test_split(
            df,
            test_size=holdout_ratio,
            stratify=df["label"],
            random_state=self.config.seed,
        )
        relative_test = self.config.test_ratio / holdout_ratio
        val_df, test_df = train_test_split(
            temp_df,
            test_size=relative_test,
            stratify=temp_df["label"],
            random_state=self.config.seed,
        )
        return (
            train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True),
        )

    def _stratified_group_three_way_split(
        self, df: pd.DataFrame, label_col: str, group_col: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Group-aware stratified split so images of the same lesion stay in the same partition."""
        # Step 1: Reserve ~15% (1/7 folds ≈ 14.3%) for test using StratifiedGroupKFold
        sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=self.config.seed)
        train_val_idx, test_idx = next(sgkf_test.split(df, df[label_col], df[group_col]))
        train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        # Step 2: Reserve ~17% of remaining (~14.5% of total) for validation
        sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=self.config.seed)
        train_idx, val_idx = next(
            sgkf_val.split(train_val_df, train_val_df[label_col], train_val_df[group_col])
        )
        train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
        val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

        return train_df, val_df, test_df
