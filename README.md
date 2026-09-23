# Custom RGB-T training data

Place matching files in `raw/images` and `raw/labels`:

```text
raw/
├── images/
│   ├── scene001.png
│   └── scene002.png
└── labels/
    ├── scene001.png
    └── scene002.png
```

Images must be aligned RGBA PNG files:

- channels 0-2: RGB
- channel 3: thermal
- label: grayscale PNG with class IDs 0-8

For inference-only thermal testing, the API also accepts a grayscale thermal PNG, JPEG, or TIFF. That path uses thermal intensity thresholds and is not equivalent to the trained RGB-T fusion model.

The preparation script resizes inputs to 640x480, resizes labels with nearest-neighbor interpolation, removes unpaired files, and creates train/val/test splits.

Run from the project root:

```powershell
py -m backend.prepare_custom_dataset
```

Prepared files are written to `data/custom/processed`.

To mix this dataset with MFNet during training after preparation:

```powershell
py -m backend.train_mfnet --data data/mfnet --extra-data data/custom/processed --augment --epochs 20 --batch-size 2
```

Only training frames are augmented. Validation and test frames are kept unchanged. Add real, aligned RGB-thermal PNGs and human-created masks; do not use ordinary RGB images with a fake alpha channel.
