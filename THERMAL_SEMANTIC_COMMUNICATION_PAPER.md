# Task-Oriented Thermal Semantic Image Communication for Night-Time Scene Understanding: An MFNet-Based Research Framework

**Manuscript status:** Research draft. Quantitative results must be generated before submission.

**Authors:** [Author names]

**Affiliations:** [Department, institution, city, country]

**Corresponding author:** [Email]

## Abstract

Thermal cameras support scene perception when visible illumination is weak, but transmitting full-resolution thermal frames can consume substantial bandwidth on constrained camera and aerial links. This paper presents a task-oriented thermal semantic image communication framework for night-time scene understanding. A sender processes paired visible-thermal observations using an MFNet-style semantic segmentation network and represents the predicted scene as a compact class-index map with optional confidence and region-of-interest information. A receiver decodes the packet into a semantic scene map for downstream monitoring. The framework is designed for evaluation on the MFNet multispectral dataset, which provides aligned visible and thermal imagery with pixel-level labels. We define a reproducible comparison between full-frame transmission, compressed-frame transmission, semantic-map transmission, and a hybrid semantic-map-plus-region-of-interest mode. Communication efficiency is measured from serialized on-wire packet bytes, while task preservation is assessed using mean intersection-over-union and class-wise recall against the dataset ground truth. The current software prototype includes MFNet-style inference, thermal-input validation, a segmentation API, and a browser interface for comparing nominal transmission modes. It does not yet implement a validated sender-receiver channel or measure on-wire bandwidth; its displayed packet sizes are estimates. Accordingly, this manuscript specifies the research method and implementation status without claiming unmeasured bandwidth savings or segmentation performance. The proposed evaluation provides a basis for testing whether semantic thermal representations can reduce transmitted data while retaining useful scene-level information.

**Keywords:** semantic communication, thermal imaging, RGB-T, multispectral semantic segmentation, MFNet, task-oriented communication, night-time vision, image transmission

## 1. Introduction

Night-time perception systems for traffic infrastructure, mobile robots, and aerial platforms operate under limited illumination and may also face restricted wireless capacity. A conventional imaging pipeline transmits pixels to a remote receiver, where a perception model interprets the scene. This design spends communication resources on visual details that may not be needed for the receiver's task. Task-oriented or semantic communication instead aims to transmit information that preserves the meaning or task output required at the destination [1, 2].

Thermal imagery is a useful modality in this setting because it measures infrared radiance rather than visible color. In paired visible-thermal systems, visible and thermal channels provide complementary appearance and heat-pattern information. The MFNet dataset and associated multispectral segmentation work provide a public benchmark for evaluating semantic segmentation with aligned RGB and thermal observations [3]. Pixel-wise semantic predictions can be represented as a class-index map, which can be much smaller than a full image when encoded efficiently. That representation is not automatically useful or efficient, however: its rate depends on resolution, class entropy, spatial structure, packet metadata, framing, and any requested visual evidence. Its utility depends on whether the receiver's task remains accurate after transmission.

This paper formulates a thermal semantic image communication experiment around MFNet. The sender runs RGB-thermal segmentation and encodes the resulting map for transmission. The receiver reconstructs the class map and may optionally receive selected image crops for verification. We compare this representation to image-based baselines under equivalent evaluation conditions.

The research questions are:

- **RQ1:** How much does a losslessly encoded semantic label map reduce transmitted payload relative to full-frame RGB-thermal image transmission?
- **RQ2:** What task performance is retained at the receiver, measured by semantic segmentation metrics, as a function of payload rate?
- **RQ3:** Does a hybrid packet that adds selected thermal regions of interest improve task utility enough to justify its additional payload?
- **RQ4:** How do image conditions, class distribution, and packet loss affect the rate-utility trade-off?

The intended contribution is a reproducible system and evaluation protocol, not a claim that the current prototype has already demonstrated a specific reduction or accuracy improvement. The paper's contributions are:

1. A thermal semantic communication formulation that maps paired RGB-thermal frames to a compact semantic packet.
2. A comparison protocol for full-frame, compressed-frame, semantic-only, and hybrid transmission.
3. A rate-utility evaluation using actual serialized packet sizes and MFNet segmentation metrics.
4. A reference implementation path connecting an MFNet-style sender, packet encoder/decoder, and receiver-side semantic map.
5. An implementation-status analysis that distinguishes functions present in the project from experiments and communication components still to be completed.

## 2. Background and Related Work

### 2.1 Multispectral semantic segmentation

Multispectral semantic segmentation combines information from visible and infrared sensors to assign a category to each pixel. Ha et al. introduced the MFNet work for real-time semantic segmentation with multispectral scenes [3]. The dataset contains registered RGB and thermal samples with semantic annotations and is relevant to night-time road-scene analysis. The current project uses an RGBA storage convention for four input planes: RGB in channels 0-2 and thermal intensity in channel 3. Alpha is therefore thermal data, not transparency.

The project network is a two-stream convolutional implementation inspired by MFNet-style RGB-thermal fusion. One stream encodes three visible channels and another encodes one thermal channel; intermediate features are fused and decoded into nine semantic classes. The manuscript uses the term **MFNet-style** for the repository model unless the authors verify architectural equivalence with the exact published MFNet implementation and checkpoint provenance.

### 2.2 Semantic image communication

Semantic image coding and task-oriented communication have studied transmitting learned representations or task-relevant information rather than conventional image samples [1, 2]. For scene monitoring, the receiver may need to know the locations and classes of roads, vehicles, people, and other scene elements rather than reproduce every sensor pixel. A segmentation map can serve as a task representation, but it is not itself proof of communication efficiency: the packet must include all bytes required to decode and interpret it, and the task quality must be measured at the receiver.

This work focuses on a transparent semantic representation: a raster of class IDs plus packet metadata. This choice makes the receiver representation interpretable and allows the semantic map to be decoded without a learned latent decoder. It also exposes a clear trade-off: reducing spatial resolution, quantizing the map, or dropping low-priority classes can reduce rate while potentially reducing task performance.

### 2.3 Distinction from image compression

Conventional image compression aims to reconstruct an image with acceptable visual distortion. Semantic communication instead evaluates whether task-relevant meaning survives transmission. The experiments therefore compare both payload size and semantic task quality. Where an image reconstruction is included, it is reported as a separate visual-fidelity measure and is not substituted for task utility.

## 3. Proposed System

### 3.1 End-to-end architecture

The proposed evaluation uses four logical stages:

```text
Paired RGB + thermal capture
        -> registration and normalization
        -> MFNet-style segmentation at sender
        -> semantic packet serialization and transmission
        -> packet validation and decoding at receiver
        -> semantic scene map and task metrics
```

In the semantic-only mode, the receiver obtains the decoded label map and associated metadata, not the full source frame. In hybrid mode, the sender additionally includes a bounded number of sensor crops selected by a predetermined policy. The crop policy and crop bytes must be recorded so the communication comparison is reproducible.

### 3.2 Sensor representation

Each MFNet sample is treated as an aligned four-channel tensor:

$$X \in [0,1]^{H \times W \times 4}, \qquad X = [R,G,B,T]$$

where $R,G,B$ are visible channels and $T$ is thermal intensity. For the repository's expected sample size, $H=480$ and $W=640$. The semantic target is a class-index image:

$$Y \in \{0,1,\ldots,8\}^{H \times W}.$$

The nine classes used by the project are unlabeled, road, sidewalk, building, pole, vegetation, tree, car, and person. Any conversion from source dataset pixel IDs to these IDs must be explicitly documented and verified against the official dataset files before training or evaluation.

### 3.3 Sender model

The sender model outputs logits $Z=f_\theta(X)$ and a predicted label map:

$$\hat{Y}_{s}(i,j)=\arg\max_{c \in \{0,\ldots,8\}} Z_{i,j,c}.$$

The repository's MFNet-style network has separate RGB and thermal encoders, a feature-fusion block, a skip-connected decoder, and a nine-class output head. Training currently uses pixel-wise cross-entropy and AdamW. Optional augmentation includes horizontal flipping, mild RGB intensity scaling, and additive thermal noise; it is applied to training data only.

For a valid research result, the chosen model checkpoint must be trained or fine-tuned under a documented procedure, selected using validation data, and evaluated once on held-out test data. The provenance and training history of the currently stored `weights/mfnet.pt` checkpoint must be established before using it to support paper results.

### 3.4 Semantic packet format

A minimum semantic packet should contain:

```json
{
  "schema_version": 1,
  "frame_id": "camera-01-00001234",
  "timestamp": "UTC timestamp",
  "sensor_contract": "rgb-plus-thermal",
  "model_id": "mfnet-style-checkpoint-id",
  "width": 640,
  "height": 480,
  "class_map_codec": "png-indexed-or-rle",
  "class_map": "binary payload",
  "optional_regions": []
}
```

The JSON shown is illustrative; binary payloads should not be base64-encoded in the byte-rate experiment unless base64 is part of every compared method. A binary container with explicit versioning, lengths, checksums, and timestamps is preferable. Report payload bytes and total on-wire bytes separately. On-wire accounting includes message headers, schema fields, codec metadata, transport framing, and retransmission overhead where applicable.

The class map must be encoded as class IDs, not an RGBA color visualization, because a rendered palette adds avoidable bytes and is intended for display. The receiver applies a palette only after decoding. Candidate lossless class-map encoders include PNG indexed-color and run-length plus entropy coding. The selected codec must be implemented and held fixed across comparisons.

### 3.5 Transmission modes

Four modes are specified:

1. **Raw full frame:** transmit the uncompressed RGB-thermal array. This is an upper-rate reference and not a practical codec baseline.
2. **Compressed full frame:** transmit RGB and thermal planes using a stated, reproducible image codec and settings. For example, encode RGB with JPEG at reported quality and thermal as lossless PNG; include all files and metadata in the byte count.
3. **Semantic-only:** transmit the encoded class-index map and required metadata. Do not include the source frame or reconstruction image.
4. **Hybrid:** transmit the semantic packet plus selected thermal or RGB-thermal crops. Crop selection must be identical across experiments or defined by an explicit algorithm, and crop payloads count toward the total rate.

A second semantic-only variant may downsample the class map or transmit class-specific regions, but each rate setting must be evaluated independently for task performance. The current browser interface has labels for semantic, hybrid, and full-frame modes but does not yet implement these sender/receiver transports.

### 3.6 Receiver

The receiver parses and validates the packet, decodes the class-index map, maps IDs to class names, and renders a scene map. For task-quality evaluation, the decoded receiver map is compared with ground truth. If a hybrid mode includes crops, the receiver may display them alongside the map; it must not silently use the crop to modify segmentation output unless a receiver-side refinement algorithm is defined and evaluated.

## 4. Dataset and Experimental Protocol

### 4.1 MFNet dataset

The primary dataset is MFNet, a multispectral road-scene dataset introduced with the MFNet work [3]. The workspace contains 1,606 image files and 1,569 label files at the time of the implementation inventory; the paired set is formed from matching image-label stems. The training, validation, and test list files in this project contain 1,255, 157, and 157 names respectively. The repository also contains `test_day.txt` and `test_night.txt`. The authors must verify that the workspace files match the official MFNet release and document exact versions, licenses, image-label pairing, invalid or unpaired samples, and class-ID mapping.

The current project split-generation helper randomly shuffles filenames. If adjacent frames from the same recording can appear in multiple splits, this risks temporal leakage and overly optimistic estimates. Main results should use official MFNet splits where available, especially the dataset's day/night test lists, and should not regenerate or tune on the official test data. If the official split does not ensure recording-level separation, report that limitation and add a sequence-level grouped evaluation if sequence identifiers are available.

The paper should report split counts from the exact files used, class distributions per split, and hashes or version identifiers for the lists. Do not describe the current random split as a sequence-independent split.

### 4.2 Compared systems

The experiments should include:

- **Sender prediction reference:** evaluate the sender's predicted map before communication; this establishes the upper bound for lossless semantic-map transport.
- **Thermal-only threshold baseline:** the repository's grayscale thermal path uses hand-set intensity thresholds. Report it as a heuristic baseline, not as a learned MFNet result.
- **RGB-T semantic-only:** encode the MFNet-style predicted label map and send it without source pixels.
- **Compressed RGB-T image:** send compressed sensor frames and evaluate the same segmentation model at the receiver.
- **Hybrid RGB-T semantic plus crops:** add the specified source crops and account for their bytes.
- **Optional RGB-only ablation:** train and evaluate a properly configured RGB-only model; do not infer RGB-only performance from the thermal threshold profile.

All compared learned systems should use the same train/validation/test protocol and report checkpoint provenance. If a compressed image is decoded and then re-segmented at the receiver, report that inference time as receiver compute cost.

### 4.3 Communication conditions

First report a lossless, error-free link experiment to isolate representation rate. Then, if possible, simulate channel impairment using a stated packet-loss probability, bit-error model, bandwidth cap, and retransmission policy. Measure delivery ratio, receiver decode failures, task metric after transmission, and end-to-end latency. Do not claim real radio performance from a software-only byte estimate.

### 4.4 Metrics

#### Payload and link rate

Let $B_m$ denote total serialized bytes for method $m$, including all application metadata. For on-wire rate, let $B_m^{wire}$ additionally include transport framing and retransmission overhead. Report mean, median, 95th percentile, and maximum across the test set.

Relative payload reduction against the compressed-frame baseline is:

$$\rho_m = 1 - \frac{\sum_{n=1}^{N} B_{m,n}^{wire}}{\sum_{n=1}^{N} B_{frame,n}^{wire}}.$$

Report raw-frame reduction separately, because comparing against uncompressed pixels can exaggerate practical savings.

#### Task utility

Report mean intersection-over-union (mIoU), per-class IoU, pixel accuracy, and per-class precision and recall. For each communication method, evaluate the receiver output against ground truth, not against a sender-generated mask alone. Report person and car recall separately because small or safety-relevant objects can disappear while pixel accuracy remains high.

A rate-utility curve plots receiver mIoU against bits per pixel or bytes per frame. For a semantic-only lossless map, receiver mIoU should match sender-map mIoU if serialization and decoding are correct. For quantized, downsampled, or packet-impaired variants, quantify the degradation.

#### Runtime

Measure sender inference latency, packet encoding latency, receiver decoding latency, receiver inference latency when applicable, and end-to-end latency. Report hardware model, software versions, input resolution, warm-up count, number of repetitions, and synchronization procedure. Report CPU and target edge hardware separately.

### 4.5 Ablations

At minimum, evaluate:

1. Lossless class map versus palette-rendered mask.
2. PNG index encoding versus run-length/entropy coding.
3. Full-resolution versus downsampled semantic maps.
4. Semantic-only versus semantic-plus-crops at several crop budgets.
5. RGB-T model versus grayscale thermal heuristic.
6. Day and night subsets.
7. Packet loss and low-rate channel conditions.

## 5. Results

**This section must be populated with measurements before submission.** No bandwidth or accuracy values are asserted in this draft.

### 5.1 Dataset and model

| Split | Samples | Day/night composition | Notes |
|---|---:|---|---|
| Train | [measure] | [report] | [official/grouped protocol] |
| Validation | [measure] | [report] | [report] |
| Test day | [measure] | Day | Official list/version to record |
| Test night | [measure] | Night | Official list/version to record |

| Model | Checkpoint ID | Training protocol | mIoU | Pixel accuracy |
|---|---|---|---:|---:|
| MFNet-style RGB-T | [record] | [record] | [measure] | [measure] |
| Thermal heuristic | N/A | Fixed thresholds | [measure] | [measure] |

### 5.2 Communication rate and task quality

| Method | Mean bytes/frame | 95th percentile bytes | Bits/pixel | Receiver mIoU | Person recall | Car recall | Relative reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw RGB-T | [measure] | [measure] | [measure] | [measure] | [measure] | [measure] | Reference |
| Compressed RGB-T | [measure] | [measure] | [measure] | [measure] | [measure] | [measure] | [measure] |
| Semantic-only | [measure] | [measure] | [measure] | [measure] | [measure] | [measure] | [measure] |
| Hybrid | [measure] | [measure] | [measure] | [measure] | [measure] | [measure] | [measure] |

### 5.3 Runtime and channel robustness

| Mode | Sender inference (ms) | Encode (ms) | Decode (ms) | End-to-end (ms) | Delivery rate |
|---|---:|---:|---:|---:|---:|
| Compressed frame | [measure] | [measure] | [measure] | [measure] | [measure] |
| Semantic-only | [measure] | [measure] | [measure] | [measure] | [measure] |
| Hybrid | [measure] | [measure] | [measure] | [measure] | [measure] |

Report per-condition results for day, night, adverse illumination, and any additional subsets supported by ground truth. Avoid causal statements unless supported by a controlled comparison and appropriate statistical analysis.

## 6. Discussion

Semantic-map transmission has an inherent task-utility ceiling: it cannot convey source details that are not represented in the class map. When the sender segmentation is wrong, lossless transmission preserves the wrong prediction. Hybrid crops may help human review, but they increase rate and require an explicit crop-selection policy. Consequently, the relevant result is not a packet-size ratio alone; it is the rate-utility curve and whether the receiver retains performance for each relevant class and condition.

A fair comparison must include practical compressed-image baselines, account for the complete serialized packet, and use the same source frames and test labels. The rate comparison should include class-map encoding, timestamps, camera/model identifiers, framing, and any optional image crops. Browser-estimated mask bytes are not a substitute for this measurement.

The MFNet benchmark is a suitable starting point for RGB-thermal road-scene experiments, but a benchmark result does not establish performance on a particular government camera, drone payload, geography, or population. These conditions require separate data, permissions, evaluation, and review.

## 7. Implementation Status and Reproducibility

The repository currently provides:

- An MFNet-style four-channel network and inference adapter.
- RGB-thermal RGBA inference and a separate grayscale thermal threshold path.
- Dataset loading and custom paired-data preparation.
- Training with cross-entropy and AdamW, plus optional training augmentation.
- A FastAPI image endpoint and browser visualization interface.
- A UI with semantic, hybrid, and full-frame labels and estimated byte comparisons.

The repository does **not yet** provide:

- A binary semantic packet encoder/decoder used by a sender and receiver.
- A real network transmission test or channel simulator.
- Verified on-wire byte accounting.
- A validated semantic-only mode that omits the reconstructed source frame from the API response.
- Evidence that UI size estimates equal bytes transmitted.
- Published test-set accuracy, rate-utility, latency, or robustness results.

In particular, the current API response includes both a mask and an image reconstruction. The current browser computes an estimated semantic packet size from mask and description lengths; it does not measure the complete HTTP payload and does not perform an independent receiver decode over a communication link. Therefore the present implementation should be described as a **semantic communication prototype and measurement interface**, not as an experimentally validated bandwidth-saving system.

For reproducibility, record:

- MFNet release/version, license, paired sample count, and split file hashes.
- Exact class-ID mapping and any invalid labels or unpaired images.
- Source-code revision, model architecture, initialization, and checkpoint hash.
- Random seeds and training/validation selection procedure.
- Python, PyTorch, Pillow, NumPy, and operating-system versions.
- Hardware, power mode, and thermal camera/RGB sensor details where applicable.
- Packet schema, codec versions, codec settings, and byte-count boundary.
- Metric implementation, ignored-label policy, and confidence intervals or repeated-run variation.

The training script currently reports validation pixel accuracy but does not calculate mIoU, select a best checkpoint, or evaluate the test split. These capabilities and a sequence-safe evaluation procedure must be added or implemented independently for the results in this paper.

## 8. Limitations, Ethics, and Responsible Use

This manuscript describes a research framework. The grayscale thermal path is a hand-set intensity heuristic, not a learned thermal semantic segmentation model. The learned branch requires aligned RGB and thermal channels. The repository has no verified additional, independently collected government or drone dataset. It also lacks multi-object tracking, RTSP ingestion, flight telemetry, and a tested radio transport layer.

Semantic maps can leak sensitive scene information even if raw imagery is not transmitted. The system should not be described as privacy-preserving without a threat model and privacy evaluation. Face or plate obfuscation, access logging, retention controls, encryption, and human review are separate requirements. Confidence values exposed by the prototype are not calibrated probabilities unless calibration is measured.

Any field collection or deployment must follow applicable privacy, research ethics, aviation, public-road, data retention, and institutional requirements. The tool must not be the sole basis for consequential enforcement or government decisions. Results should include failure cases and per-class errors, not only aggregate metrics.

## 9. Conclusion

This paper defines a task-oriented thermal semantic image communication study built around RGB-thermal semantic segmentation and the MFNet benchmark. The proposed sender converts aligned RGB-thermal frames into semantic class maps; the receiver decodes these representations and evaluates task utility while communication rate is measured from complete serialized packets. Full-frame, compressed-frame, semantic-only, and hybrid modes provide a structured comparison. The current project supplies the segmentation, inference, dataset, and visualization foundation, but does not yet implement or validate end-to-end communication. The next steps are to implement the packet codec and receiver, use defensible MFNet splits, retrain and evaluate the model, and report measured rate-utility and latency results. Only after those experiments can claims about bandwidth savings or suitability for specific operational settings be made.

## References

[1] D. Huang, F. Gao, X. Tao, Q. Du, and J. Lu, "Toward Semantic Communications: Deep Learning-Based Image Semantic Coding," *IEEE Journal on Selected Areas in Communications*, vol. 41, no. 1, pp. 55-71, 2023. doi: [10.1109/JSAC.2022.3221999](https://doi.org/10.1109/JSAC.2022.3221999).

[2] D. Huang, X. Tao, F. Gao, and J. Lu, "Deep Learning-Based Image Semantic Coding for Semantic Communications," in *2021 IEEE Global Communications Conference (GLOBECOM)*, 2021. doi: [10.1109/GLOBECOM46510.2021.9685667](https://doi.org/10.1109/GLOBECOM46510.2021.9685667). Verify final author order and page numbers from the publisher record before submission.

[3] Q. Ha, K. Watanabe, T. Karasawa, Y. Ushiku, and T. Harada, "MFNet: Towards Real-Time Semantic Segmentation for Autonomous Vehicles with Multi-Spectral Scenes," in *2017 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pp. 5108-5115, 2017. doi: [10.1109/IROS.2017.8206396](https://doi.org/10.1109/IROS.2017.8206396).

## Pre-submission Checklist

- [ ] Confirm dataset license and citation requirements.
- [ ] Verify exact MFNet sample pairing, class mapping, and split provenance.
- [ ] Ensure there is no sequence leakage between train, validation, and test.
- [ ] Implement and test sender packet encoding and receiver decoding.
- [ ] Measure full and semantic packet bytes, including transport overhead.
- [ ] Compare against practical compressed-frame baselines.
- [ ] Train and select checkpoints using training/validation data only.
- [ ] Report held-out mIoU, per-class IoU, precision, and recall.
- [ ] Measure latency on specified hardware and report repetitions.
- [ ] Add channel impairment experiments if making wireless-link claims.
- [ ] Verify every bibliography entry against publisher metadata.
- [ ] Replace all bracketed placeholders and have a domain expert review the paper.
