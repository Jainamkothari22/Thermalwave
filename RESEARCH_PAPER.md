# Thermal Semantic Segmentation for Night-Time Scene Understanding

## Draft Research Manuscript

**Authors:** [Author names]

**Institution:** [College / Department]

**Contact:** [Email]

## Abstract

Night-time traffic monitoring and aerial observation are difficult because visible-light cameras lose contrast and object boundaries under darkness, glare, fog, and uneven illumination. This work presents a thermal semantic segmentation prototype for RGB-thermal scene understanding. The system accepts either aligned RGB-thermal frames encoded as four-channel RGBA PNG images or grayscale thermal images for thermal-only analysis. Its primary inference model is a two-encoder MFNet-style network that processes visible and thermal channels before feature fusion and pixel-level classification. A FastAPI service exposes inference metadata, masks, confidence estimates, sensor contracts, and model version information, while a browser interface supports inspection of thermal frames and segmentation outputs. The project also includes a preparation pipeline for custom aligned RGB-thermal data, training-time augmentation, API validation, and container deployment. The current implementation is intended for supervised research evaluation and not for autonomous government decision-making. Future experiments will measure mean intersection-over-union, per-class recall, false alerts, latency, and robustness across cameras, weather conditions, traffic scenes, and drone viewpoints.

**Keywords:** thermal imaging, RGB-T fusion, semantic segmentation, night-time vision, traffic monitoring, drone perception, edge inference

## 1. Introduction

Reliable perception at night is important for traffic management, infrastructure monitoring, search and rescue, and aerial observation. Standard RGB cameras depend on visible illumination and may fail when scenes contain darkness, shadows, glare, smoke, or low contrast. Thermal cameras provide complementary information because objects emit infrared radiation independently of visible illumination. However, thermal images alone can contain weak boundaries and ambiguous textures. Combining visible and thermal information can therefore improve scene understanding when the sensors are calibrated and synchronized.

This project investigates a thermal semantic segmentation pipeline that assigns a semantic class to each image pixel. The intended classes are road, sidewalk, building, pole, vegetation, tree, car, person, and unlabeled background for the MFNet-style label space. The system is designed as a research prototype with an inference API and an operator-facing visualization interface.

The contributions of this work are:

1. A four-channel RGB-thermal input contract for aligned images.
2. A two-encoder semantic segmentation architecture for visible and thermal features.
3. A thermal-only grayscale analysis path for devices that provide only thermal frames.
4. A reproducible dataset preparation and training pipeline with paired label validation.
5. An inference service that exposes model version, sensor contract, event ID, confidence method, and processing metadata.
6. A deployment-oriented readiness check and container configuration for controlled pilot testing.

The contributions should be evaluated as an engineering prototype until independent experiments are completed.

## 2. Related Work

RGB-thermal semantic segmentation combines complementary visible and infrared measurements. Existing research has explored dual-stream encoders, early fusion, late fusion, attention-based fusion, and transformer-based approaches. This project follows the dual-encoder fusion direction and uses the MFNet dataset format as a starting point.

The final paper should include verified citations for:

- The original MFNet dataset and benchmark paper.
- The MFNet or RGB-T segmentation architecture used as the model reference.
- Recent RGB-thermal segmentation methods.
- Thermal perception in autonomous driving and aerial robotics.
- Relevant evaluation protocols for semantic segmentation.

Do not add citations until the exact paper titles, authors, venues, and publication years have been verified.

## 3. System Design

### 3.1 Input representation

The trained model expects an aligned four-channel image:

```text
channel 0: visible red
channel 1: visible green
channel 2: visible blue
channel 3: thermal intensity
```

The project stores this representation in an RGBA PNG. The alpha channel is treated as thermal intensity and is not interpreted as transparency. The RGB and thermal measurements must be spatially registered before being combined.

The service also accepts grayscale thermal images in PNG, JPEG, or TIFF format. This path performs thermal-intensity segmentation using profile thresholds and is not equivalent to the learned RGB-thermal fusion model. Ordinary RGB images and ordinary webcam frames are rejected by the thermal-required production path.

### 3.2 Segmentation network

The primary model is an MFNet-style two-stream convolutional network. One encoder processes the three RGB channels and a second encoder processes the thermal channel. Features from corresponding stages are concatenated and passed through a fusion block. A decoder upsamples the fused representation and combines it with encoder skip features to produce per-pixel class logits.

The implementation uses nine output classes:

```text
0 unlabeled
1 road
2 sidewalk
3 building
4 pole
5 vegetation
6 tree
7 car
8 person
```

The current implementation should be described as an MFNet-style research implementation unless it is independently verified against the exact original architecture.

### 3.3 Training pipeline

The training pipeline loads paired RGBA images and grayscale class masks. Images are resized to 640 x 480 using bilinear interpolation, while labels use nearest-neighbor interpolation to preserve class IDs. The default split is 80% training, 10% validation, and 10% test, generated with a fixed random seed.

The training objective is cross-entropy loss. The optimizer is AdamW. Optional training augmentation applies horizontal flips, mild RGB intensity scaling, and thermal sensor noise. Augmentation is applied only to training data; validation and test data remain unchanged.

The current repository contains approximately 1,569 paired MFNet image-label samples after matching image and label filenames. The exact final count must be regenerated and recorded when the paper experiments are frozen. The custom dataset directory is prepared for additional human-labeled aligned RGB-thermal data but does not currently contain custom samples.

### 3.4 Inference service

A FastAPI service exposes the following endpoints:

- `GET /health`: liveness and supported sensor contracts.
- `GET /ready`: configuration readiness checks.
- `POST /api/segment`: image inference and metadata response.

The response includes the segmentation mask, dominant class, class counts, intensity range, confidence estimate, confidence method, camera identifier, source type, model version, sensor contract, event identifier, and processing timestamp.

The service applies upload-size limits, configurable CORS origins, optional API-key validation, content-type validation, and thermal-input validation.

## 4. Experimental Methodology

The following experiments are required before submitting quantitative claims.

### 4.1 Baselines

Compare the proposed approach against:

1. RGB-only segmentation.
2. Thermal-only segmentation.
3. Early RGB-thermal concatenation.
4. The implemented two-stream fusion model.
5. A current published RGB-thermal baseline, if reproducible.

### 4.2 Dataset protocol

Use complete video sequences or physical locations as split boundaries. Do not randomly distribute neighboring frames from one sequence across training and test sets. Record:

- Camera manufacturer and model.
- Thermal wavelength band and resolution.
- RGB resolution and frame rate.
- Calibration procedure.
- Weather and illumination conditions.
- Traffic density and scene type.
- Day/night label.
- Drone altitude and camera angle where applicable.

### 4.3 Metrics

Report at least:

- Per-class intersection-over-union.
- Mean intersection-over-union.
- Pixel accuracy as a secondary metric.
- Per-class precision and recall.
- Person and vehicle recall at night.
- False alerts per hour.
- Inference latency.
- Frames per second.
- Memory usage.
- Dropped-frame rate.
- Confidence calibration.

For operational scenarios, report results separately for clear night, rain, fog, glare, smoke, crowded roads, empty roads, and aerial viewpoints.

### 4.4 Ablation studies

Measure the effect of:

- Removing the thermal channel.
- Removing the RGB channels.
- Removing skip fusion.
- Removing augmentation.
- Changing input resolution.
- Changing the fusion stage.
- CPU versus GPU inference.

## 5. Results

This section must remain incomplete until experiments are run. Do not insert values from training loss alone.

### 5.1 Segmentation quality

| Model | mIoU | Pixel accuracy | Person recall | Car recall |
|---|---:|---:|---:|---:|
| RGB-only | [run experiment] | [run experiment] | [run experiment] | [run experiment] |
| Thermal-only | [run experiment] | [run experiment] | [run experiment] | [run experiment] |
| RGB-T fusion | [run experiment] | [run experiment] | [run experiment] | [run experiment] |

### 5.2 Runtime performance

| Hardware | Input size | FPS | Mean latency | Memory |
|---|---:|---:|---:|---:|
| CPU | 640 x 480 | [measure] | [measure] | [measure] |
| GPU / edge device | 640 x 480 | [measure] | [measure] | [measure] |

### 5.3 Robustness

| Condition | mIoU | Person recall | False alerts/hour |
|---|---:|---:|---:|
| Clear night | [measure] | [measure] | [measure] |
| Rain | [measure] | [measure] | [measure] |
| Fog | [measure] | [measure] | [measure] |
| Glare | [measure] | [measure] | [measure] |
| Drone viewpoint | [measure] | [measure] | [measure] |

## 6. Limitations and Responsible Use

The current prototype has important limitations. The grayscale thermal path uses heuristic thresholds and is not a learned thermal detector. The learned model requires aligned RGB-thermal data, but the repository does not yet contain a government-specific custom dataset. The API accepts image uploads rather than complete RTSP, drone telemetry, or multi-camera tracking streams. The system does not yet perform object tracking, event verification, license plate recognition, face recognition, or autonomous control.

Confidence values are not yet calibrated probabilities and should not be interpreted as guarantees. A thermal segmentation result is not evidence of identity, intent, or wrongdoing. Any deployment involving public surveillance requires legal review, privacy safeguards, access control, retention rules, independent testing, and human review.

The system must not be used as the sole basis for detention, enforcement, benefits decisions, or other consequential government action without appropriate authorization, validation, and human oversight.

## 7. Reproducibility

From the project root:

```powershell
py -m pip install -r requirements.txt
py -m unittest backend.test_inference -v
py -m backend.prepare_custom_dataset
py -m backend.train_mfnet --data data/mfnet --epochs 10 --batch-size 1 --output weights/mfnet-experiment.pt
```

Record the following for every experiment:

- Git commit or source archive hash.
- Dataset version and split files.
- Model configuration.
- Random seeds.
- Python and PyTorch versions.
- Hardware and operating system.
- Training duration.
- Best validation checkpoint.
- Final test metrics.

## 8. Conclusion

This work presents a thermal semantic segmentation prototype that combines visible and thermal channels through a dual-stream convolutional architecture and exposes the result through a validated inference service. The system establishes a foundation for night-time scene understanding in traffic-camera and drone research. However, operational claims require real calibrated sensors, independently labeled data, sequence-level evaluation, runtime benchmarking, security review, and human-centered deployment procedures. The next research stage is a controlled field pilot focused on measurement rather than autonomous decision-making.

## Data and Code Availability

The code and experiment configuration should be released through an institutional repository or archival service after removing sensitive imagery, credentials, deployment addresses, and restricted government data. Public datasets should be cited and redistributed only according to their licenses.

## Ethics and Compliance Statement

The authors should describe the intended use, data collection permissions, privacy protections, retention period, access controls, and human review process. If the project is evaluated on public roads or from drones, obtain the required institutional, aviation, and local permissions before collecting data.
