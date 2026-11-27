"""
v4 dataset builders (PREREGISTRATION.md §2 and §9) for the Kaggle copies attached in
Phase 1. Each builder returns, like the v1-v3 builders in data/cache_siglip.py,
    samples      list of (path, label, split_flag)  split 0 = train (shot pool),
                                                    1 = test (query pool), 2 = val (unused)
    class_ids    list[str]   raw ids (folder names / numeric ids)
    class_names  list[str]   natural-language names used in the prompts
    sources      None        (images are read from paths; videos -> middle frame)

FROZEN-TEST  caltech101, stanford_cars, fgvc_aircraft, sun397, ucf101
SOURCE       cifar100, gtsrb, omniglot          (ImageNet-1k reuses its v3 cache)

No torch at module level: builders only list files, so they can be unit-tested anywhere.
"""

import csv
import os
import random
import re
import zlib

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")

# Images per class kept in the TRAIN (shot) split. Shots need at most k = 16 per class;
# the TEST (query) split is always kept whole for FROZEN-TEST datasets.
FROZEN_TRAIN_CAP = 32


def stable_seed(*parts):
    """Same definition as data.episodes.stable_seed (crc32 of the joined parts)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# --------------------------------------------------------------------------- #
# prompts: FROZEN-TEST datasets use the CoOp template unchanged (PREREGISTRATION §4)
# --------------------------------------------------------------------------- #
V4_TEMPLATES = {
    "caltech101": ["a photo of a {}."],
    "stanford_cars": ["a photo of a {}."],
    "fgvc_aircraft": ["a photo of a {}, a type of aircraft."],
    "sun397": ["a photo of a {}."],
    "ucf101": ["a photo of a person doing {}."],
    "cifar100": ["a photo of a {}.", "a blurry photo of a {}.", "a low resolution photo of a {}."],
    "gtsrb": ['a zoomed in photo of a "{}" traffic sign.', 'a centered photo of a "{}" traffic sign.'],
    "omniglot": ["a handwritten {}.", "a drawing of the {}."],
}
# held-out classes for the legacy episodic class split stored in every cache (unused in v4
# evaluation, which always uses all classes; kept so validate() and old code still work)
V4_NUM_TEST_CLASSES = {"caltech101": 20, "stanford_cars": 40, "fgvc_aircraft": 20, "sun397": 80,
                       "ucf101": 20, "cifar100": 20, "gtsrb": 8, "omniglot": 192}

# GTSRB class names in label order (the descriptive names used for CLIP's GTSRB prompts).
GTSRB_NAMES = [
    "red and white circle 20 kph speed limit", "red and white circle 30 kph speed limit",
    "red and white circle 50 kph speed limit", "red and white circle 60 kph speed limit",
    "red and white circle 70 kph speed limit", "red and white circle 80 kph speed limit",
    "end / de-restriction of 80 kph speed limit", "red and white circle 100 kph speed limit",
    "red and white circle 120 kph speed limit", "red and white circle red car and black car no passing",
    "red and white circle red truck and black car no passing",
    "red and white triangle road intersection warning", "white and yellow diamond priority road",
    "red and white upside down triangle yield right-of-way", "stop", "empty red and white circle",
    "red and white circle no truck entry", "red circle with white horizonal stripe no entry",
    "red and white triangle with exclamation mark warning",
    "red and white triangle with black left curve approaching warning",
    "red and white triangle with black right curve approaching warning",
    "red and white triangle with black double curve approaching warning",
    "red and white triangle rough / bumpy road warning",
    "red and white triangle car skidding / slipping warning",
    "red and white triangle with merging / narrow lanes warning",
    "red and white triangle with person digging / construction / road work warning",
    "red and white triangle with traffic light approaching warning",
    "red and white triangle with person walking warning",
    "red and white triangle with child and person walking warning",
    "red and white triangle with bicyle warning", "red and white triangle with snowflake / ice warning",
    "red and white triangle with deer warning", "white circle with gray strike bar no speed limit",
    "blue circle with white right turn arrow mandatory", "blue circle with white left turn arrow mandatory",
    "blue circle with white forward arrow mandatory",
    "blue circle with white forward or right turn arrow mandatory",
    "blue circle with white forward or left turn arrow mandatory",
    "blue circle with white keep right arrow mandatory", "blue circle with white keep left arrow mandatory",
    "blue circle with white arrows indicating a traffic circle",
    "white circle with gray strike bar indicating no passing for cars has ended",
    "white circle with gray strike bar indicating no passing for trucks has ended",
]
assert len(GTSRB_NAMES) == 43

CALTECH_IGNORED = ("BACKGROUND_Google", "Faces_easy")                 # as in CoOp
CALTECH_RENAME = {"airplanes": "airplane", "Faces": "face", "Leopards": "leopard",
                  "Motorbikes": "motorbike"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def find_path(root, test, max_depth=4):
    """Breadth-first search below `root` (depth-limited, never lists image folders twice)
    for the first directory `d` with test(d) True. Returns the path or None."""
    level = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            if test(d):
                return d
            try:
                nxt.extend(sorted(e.path for e in os.scandir(d) if e.is_dir()))
            except OSError:
                continue
        level = nxt
    return None


def _has(*names):
    return lambda d: all(os.path.exists(os.path.join(d, n)) for n in names)


def _images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS))


def cap_train(samples, cap, seed_name):
    """Keep at most `cap` split-0 samples per class (seeded); other splits untouched."""
    if cap is None:
        return samples
    by_cls, rest = {}, []
    for s in samples:
        (by_cls.setdefault(s[1], []) if s[2] == 0 else rest).append(s)
    out = []
    for c in sorted(by_cls):
        lst = by_cls[c]
        if len(lst) > cap:
            rng = random.Random(stable_seed("v4-cap", seed_name, c))
            keep = sorted(rng.sample(range(len(lst)), cap))
            lst = [lst[i] for i in keep]
        out.extend(lst)
    return out + rest


def _require(path, what):
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(f"{what} not found (looked under the given --data_dir)")
    return path


# --------------------------------------------------------------------------- #
# FROZEN-TEST
# --------------------------------------------------------------------------- #
def build_caltech101(data_dir, max_per_class=None):
    """101_ObjectCategories/<class>/*.jpg. Seeded per-class 50/20/30 train/val/test split,
    seed stable_seed('v4-split', 'caltech101') (PREREGISTRATION §9)."""
    root = _require(find_path(data_dir, lambda d: os.path.basename(d) == "101_ObjectCategories"
                              and os.path.isdir(os.path.join(d, "accordion"))), "101_ObjectCategories")
    folders = sorted(f for f in os.listdir(root)
                     if os.path.isdir(os.path.join(root, f)) and f not in CALTECH_IGNORED)
    assert len(folders) == 100, f"expected 100 Caltech101 classes, found {len(folders)}"
    rng = random.Random(stable_seed("v4-split", "caltech101"))
    samples = []
    for label, f in enumerate(folders):
        files = _images(os.path.join(root, f))
        order = list(range(len(files)))
        rng.shuffle(order)
        n_tr = round(0.5 * len(files))
        n_va = round(0.2 * len(files))
        for rank, i in enumerate(order):
            flag = 0 if rank < n_tr else (2 if rank < n_tr + n_va else 1)
            samples.append((files[i], label, flag))
    names = [CALTECH_RENAME.get(f, f).replace("_", " ") for f in folders]
    return cap_train(samples, FROZEN_TRAIN_CAP, "caltech101"), folders, names, None


def build_stanford_cars(data_dir, max_per_class=None):
    """cars_train/ + devkit/cars_train_annos.mat, cars_test/ + cars_test_annos_withlabels.mat."""
    from scipy.io import loadmat
    root = _require(find_path(data_dir, _has("cars_train", "cars_test", "devkit")), "stanford_cars root")
    meta = loadmat(os.path.join(root, "devkit", "cars_meta.mat"), squeeze_me=True)
    names = [str(n) for n in meta["class_names"]]
    assert len(names) == 196, f"expected 196 car classes, found {len(names)}"
    test_annos = os.path.join(root, "cars_test_annos_withlabels.mat")
    if not os.path.isfile(test_annos):
        test_annos = _require(find_path(data_dir, _has("cars_test_annos_withlabels.mat")),
                              "cars_test_annos_withlabels.mat")
        test_annos = os.path.join(test_annos, "cars_test_annos_withlabels.mat")
    samples = []
    for flag, img_dir, mat in ((0, "cars_train", os.path.join(root, "devkit", "cars_train_annos.mat")),
                               (1, "cars_test", test_annos)):
        ann = loadmat(mat, squeeze_me=True)["annotations"]
        for a in ann:
            samples.append((os.path.join(root, img_dir, str(a["fname"])), int(a["class"]) - 1, flag))
    return cap_train(samples, FROZEN_TRAIN_CAP, "stanford_cars"), [str(i + 1) for i in range(196)], names, None


def build_fgvc_aircraft(data_dir, max_per_class=None):
    """fgvc-aircraft-2013b/data: variants.txt, images_variant_{trainval,test}.txt, images/<id>.jpg."""
    d = _require(find_path(data_dir, _has("variants.txt", "images_variant_test.txt")), "fgvc-aircraft data/")
    with open(os.path.join(d, "variants.txt"), encoding="utf-8") as f:
        variants = [ln.strip() for ln in f if ln.strip()]
    assert len(variants) == 100, f"expected 100 aircraft variants, found {len(variants)}"
    idx = {v: i for i, v in enumerate(variants)}
    samples = []
    for flag, fname in ((0, "images_variant_trainval.txt"), (1, "images_variant_test.txt")):
        with open(os.path.join(d, fname), encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                img_id, variant = ln.split(" ", 1)
                samples.append((os.path.join(d, "images", img_id + ".jpg"), idx[variant], flag))
    return cap_train(samples, FROZEN_TRAIN_CAP, "fgvc_aircraft"), variants, list(variants), None


def sun397_name(cls_path):
    """'/b/bakery/shop' -> 'shop bakery' (CoOp: drop the letter dir, reverse, join)."""
    parts = cls_path.strip().strip("/").split("/")[1:]
    return " ".join(p.replace("_", " ") for p in parts[::-1])


def build_sun397(data_dir, max_per_class=None):
    """Official partition 01: Training_01.txt / Testing_01.txt (50 + 50 per class)."""
    img_root = _require(find_path(data_dir, lambda d: os.path.isfile(os.path.join(d, "ClassName.txt"))
                                  and os.path.isdir(os.path.join(d, "a"))), "SUN397 image root")
    split_dir = _require(find_path(data_dir, _has("Training_01.txt", "Testing_01.txt")), "SUN397 partitions")
    with open(os.path.join(img_root, "ClassName.txt"), encoding="utf-8") as f:
        cls_paths = [ln.strip() for ln in f if ln.strip()]
    assert len(cls_paths) == 397, f"expected 397 SUN397 classes, found {len(cls_paths)}"
    idx = {c: i for i, c in enumerate(cls_paths)}
    samples = []
    for flag, fname in ((0, "Training_01.txt"), (1, "Testing_01.txt")):
        with open(os.path.join(split_dir, fname), encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    samples.append((os.path.join(img_root, ln.lstrip("/")), idx[os.path.dirname(ln)], flag))
    names = [sun397_name(c) for c in cls_paths]
    return cap_train(samples, FROZEN_TRAIN_CAP, "sun397"), cls_paths, names, None


def split_camel(name):
    """'ApplyEyeMakeup' -> 'Apply Eye Makeup'; 'YoYo' -> 'Yo Yo'."""
    return " ".join(re.findall(r"[A-Z][^A-Z]*|[^A-Z]+", name)).strip()


def build_ucf101(data_dir, max_per_class=None):
    """Official split 1 (trainlist01 / testlist01); each video -> its middle frame."""
    split_dir = _require(find_path(data_dir, _has("classInd.txt", "trainlist01.txt", "testlist01.txt")),
                         "ucfTrainTestlist")
    vid_root = _require(find_path(data_dir, lambda d: os.path.basename(d) == "UCF-101"
                                  or os.path.isdir(os.path.join(d, "ApplyEyeMakeup"))), "UCF-101 videos")
    with open(os.path.join(split_dir, "classInd.txt"), encoding="utf-8") as f:
        cls = [ln.split()[1] for ln in f if ln.strip()]
    assert len(cls) == 101, f"expected 101 UCF101 classes, found {len(cls)}"
    label_of = {c.lower(): i for i, c in enumerate(cls)}
    # case-insensitive index of the files on disk (the official lists and folders disagree
    # on case for a few classes, e.g. HandstandPushups / HandStandPushups)
    on_disk = {}
    for folder in os.listdir(vid_root):
        fdir = os.path.join(vid_root, folder)
        if os.path.isdir(fdir):
            for v in os.listdir(fdir):
                on_disk[f"{folder}/{v}".lower()] = os.path.join(fdir, v)
    samples, missing = [], []
    for flag, fname in ((0, "trainlist01.txt"), (1, "testlist01.txt")):
        with open(os.path.join(split_dir, fname), encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                rel = ln.split()[0]
                path = on_disk.get(rel.lower())
                if path is None:
                    missing.append(rel)
                    continue
                samples.append((path, label_of[rel.split("/")[0].lower()], flag))
    if missing:
        raise FileNotFoundError(f"{len(missing)} UCF101 videos listed in the split are missing, "
                                f"e.g. {missing[:3]}")
    names = [split_camel(c) for c in cls]
    return cap_train(samples, FROZEN_TRAIN_CAP, "ucf101"), cls, names, None


# --------------------------------------------------------------------------- #
# SOURCE (meta-training only)
# --------------------------------------------------------------------------- #
def build_cifar100(data_dir, max_per_class=None):
    """cifar100/{train,test}/<class>/*.png; 60 train + 40 test images per class kept."""
    root = _require(find_path(data_dir, lambda d: os.path.isdir(os.path.join(d, "train", "apple"))),
                    "cifar100 root")
    classes = sorted(os.listdir(os.path.join(root, "train")))
    assert len(classes) == 100, f"expected 100 CIFAR-100 classes, found {len(classes)}"
    samples = []
    for label, c in enumerate(classes):
        for flag, sub, n in ((0, "train", 60), (1, "test", 40)):
            files = _images(os.path.join(root, sub, c))
            rng = random.Random(stable_seed("v4-source", "cifar100", sub, c))
            samples += [(p, label, flag) for p in sorted(rng.sample(files, min(n, len(files))))]
    return samples, classes, [c.replace("_", " ") for c in classes], None


def build_gtsrb(data_dir, max_per_class=None):
    """Train/<id>/*.png and Test.csv (ClassId, Path); 60 train + 40 test images per class kept."""
    root = _require(find_path(data_dir, _has("Train", "Test.csv")), "GTSRB root")
    samples = []
    for label in range(43):
        files = _images(os.path.join(root, "Train", str(label)))
        rng = random.Random(stable_seed("v4-source", "gtsrb", "train", label))
        samples += [(p, label, 0) for p in sorted(rng.sample(files, min(60, len(files))))]
    by_cls = {}
    with open(os.path.join(root, "Test.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_cls.setdefault(int(row["ClassId"]), []).append(os.path.join(root, row["Path"]))
    for label in range(43):
        files = sorted(by_cls.get(label, []))
        rng = random.Random(stable_seed("v4-source", "gtsrb", "test", label))
        samples += [(p, label, 1) for p in sorted(rng.sample(files, min(40, len(files))))]
    return samples, [str(i) for i in range(43)], list(GTSRB_NAMES), None


def build_omniglot(data_dir, max_per_class=None):
    """images_background/<alphabet>/<characterNN>/*.png: 964 classes x 20 drawings,
    split 12 train / 8 test per class. Text is deliberately weak (low zero-shot domain)."""
    root = _require(find_path(data_dir, lambda d: os.path.basename(d) == "images_background"), "images_background")
    samples, ids, names = [], [], []
    for alphabet in sorted(os.listdir(root)):
        adir = os.path.join(root, alphabet)
        if not os.path.isdir(adir):
            continue
        for ch in sorted(os.listdir(adir)):
            cdir = os.path.join(adir, ch)
            if not os.path.isdir(cdir):
                continue
            label = len(ids)
            files = _images(cdir)
            samples += [(p, label, 0 if i < 12 else 1) for i, p in enumerate(files)]
            ids.append(f"{alphabet}/{ch}")
            num = re.sub(r"\D", "", ch).lstrip("0") or "0"
            names.append(f"character {num} of the {alphabet.replace('_', ' ')} alphabet")
    assert len(ids) == 964, f"expected 964 Omniglot background characters, found {len(ids)}"
    return samples, ids, names, None


V4_BUILDERS = {
    "caltech101": build_caltech101, "stanford_cars": build_stanford_cars,
    "fgvc_aircraft": build_fgvc_aircraft, "sun397": build_sun397, "ucf101": build_ucf101,
    "cifar100": build_cifar100, "gtsrb": build_gtsrb, "omniglot": build_omniglot,
}


# --------------------------------------------------------------------------- #
# image loading (videos -> middle frame, as in CoOp's UCF101)
# --------------------------------------------------------------------------- #
def middle_frame(path):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(path)
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame = None
        if n > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
            ok, frame = cap.read()
            if not ok:
                frame = None
        if frame is None:                      # unreliable frame count / seek: decode all
            cap.release()
            cap = cv2.VideoCapture(path)
            frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            if not frames:
                raise IOError(f"could not decode any frame from {path}")
            frame = frames[len(frames) // 2]
    finally:
        cap.release()
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def load_image(path):
    from PIL import Image
    if path.lower().endswith(VIDEO_EXTS):
        return middle_frame(path)
    return Image.open(path)
