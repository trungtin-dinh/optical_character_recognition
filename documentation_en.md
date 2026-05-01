## Table of Contents

1. [Image Pre-processing for OCR](#1-image-pre-processing-for-ocr)
   - 1.1 [Rescaling: Bicubic Upscaling and Area-Based Downscaling](#11-rescaling-bicubic-upscaling-and-area-based-downscaling)
   - 1.2 [Non-Local Means Denoising](#12-non-local-means-denoising)
   - 1.3 [Otsu's Global Thresholding](#13-otsus-global-thresholding)
   - 1.4 [Adaptive Gaussian Thresholding](#14-adaptive-gaussian-thresholding)
   - 1.5 [Polarity Correction](#15-polarity-correction)
   - 1.6 [Mathematical Morphology](#16-mathematical-morphology)
2. [Connected Component Analysis for Character Segmentation](#2-connected-component-analysis-for-character-segmentation)
3. [Template Matching OCR](#3-template-matching-ocr)
   - 3.1 [End-to-End Pipeline Overview](#31-end-to-end-pipeline-overview)
   - 3.2 [Template Generation and Normalisation](#32-template-generation-and-normalisation)
   - 3.3 [Cosine Similarity as a Recognition Metric](#33-cosine-similarity-as-a-recognition-metric)
   - 3.4 [Line Grouping by Vertical Proximity](#34-line-grouping-by-vertical-proximity)
   - 3.5 [Word Spacing from Inter-Character Gap](#35-word-spacing-from-inter-character-gap)
4. [Seven-Segment Display OCR](#4-seven-segment-display-ocr)
   - 4.1 [Segment Layout and Encoding](#41-segment-layout-and-encoding)
   - 4.2 [Digit Localisation by Column Projection](#42-digit-localisation-by-column-projection)
   - 4.3 [Segment Activation by Area Ratio](#43-segment-activation-by-area-ratio)
   - 4.4 [Hamming-Distance Nearest-Neighbour Decoding](#44-hamming-distance-nearest-neighbour-decoding)
5. [Tesseract OCR](#5-tesseract-ocr)
   - 5.1 [Historical Context: from Heuristics to LSTM](#51-historical-context-from-heuristics-to-lstm)
   - 5.2 [The Tesseract 4/5 LSTM Pipeline](#52-the-tesseract-45-lstm-pipeline)
   - 5.3 [Page Segmentation Modes (PSM)](#53-page-segmentation-modes-psm)
   - 5.4 [Multi-Language Support](#54-multi-language-support)
6. [EasyOCR: CRAFT Detection and CRNN Recognition](#6-easyocr-craft-detection-and-crnn-recognition)
   - 6.1 [CRAFT Text Region Detection](#61-craft-text-region-detection)
   - 6.2 [CRNN Sequence Recognition](#62-crnn-sequence-recognition)
   - 6.3 [Connectionist Temporal Classification (CTC)](#63-connectionist-temporal-classification-ctc)

---

## 1. Image Pre-processing for OCR

Raw document images are subject to a wide range of degradations: uneven illumination, sensor noise, blur, low contrast, and variable backgrounds. A robust pre-processing pipeline is therefore essential to maximise the signal available to any downstream recognition engine, whether classical or learning-based. The pipeline applied here consists of optional rescaling, denoising, binarisation, and morphological refinement.

### 1.1 Rescaling: Bicubic Upscaling and Area-Based Downscaling

Many OCR failures on low-resolution images arise because character stroke widths fall below the minimum pixel count needed for reliable recognition. Upscaling the image by a factor $s > 1$ before recognition is a simple but effective remedy.

**Upscaling** is performed using **bicubic interpolation**, which estimates the value of a new pixel at sub-pixel position $(x, y)$ as a weighted sum of the $4 \times 4$ grid of nearest neighbours in the original image:

$$
f(x, y) = \sum_{i=-1}^{2} \sum_{j=-1}^{2} f(x_0 + i,\, y_0 + j)\; W_c(x - x_0 - i)\; W_c(y - y_0 - j)
$$

where $(x_0, y_0) = (\lfloor x \rfloor, \lfloor y \rfloor)$ is the integer part of the position and $W_c$ is the **cubic convolution kernel**:

$$
W_c(t) = \begin{cases}
(a+2)|t|^3 - (a+3)|t|^2 + 1 & |t| \leq 1 \\
a|t|^3 - 5a|t|^2 + 8a|t| - 4a & 1 < |t| < 2 \\
0 & \text{otherwise}
\end{cases}
$$

with $a = -0.5$ (the standard choice in image processing, Keys 1981). Bicubic interpolation achieves $C^1$ continuity (continuous first derivative across pixel boundaries), producing smoother results than bilinear interpolation ($C^0$) while being computationally cheaper than higher-order spline methods. In the context of OCR, this smoother reconstruction reduces ringing artefacts around thin strokes that would otherwise confuse the binarisation step.

**Downscaling** ($s < 1$) is performed using **area interpolation** (equivalent to box filtering), which computes each output pixel as the average of all input pixels that fall within the corresponding source area. This is the optimal anti-aliasing method for reduction: it suppresses high-frequency content above the new Nyquist frequency, preventing Moiré artefacts and aliasing at stroke edges. Bicubic interpolation, by contrast, introduces ringing when used for downscaling. Downscaling is useful for very high-resolution scans where recognition is slow and the excess resolution provides no additional information to the OCR engine.

### 1.2 Non-Local Means Denoising

Sensor noise, JPEG compression artefacts, and scan noise are modelled as **additive white Gaussian noise (AWGN)**:

$$
g[m, n] = f[m, n] + \eta[m, n], \quad \eta[m, n] \sim \mathcal{N}(0, \sigma^2)
$$

The **Non-Local Means (NLM)** filter (Buades et al., 2005) restores the clean image by exploiting the self-similarity of natural images. The restored value at pixel $\mathbf{p}$ is a weighted average over all pixels $\mathbf{q}$ in a search window $\Omega$:

$$
\hat{f}[\mathbf{p}] = \frac{1}{Z(\mathbf{p})} \sum_{\mathbf{q} \in \Omega} w(\mathbf{p}, \mathbf{q})\; g[\mathbf{q}]
$$

where $Z(\mathbf{p}) = \sum_{\mathbf{q}} w(\mathbf{p}, \mathbf{q})$ is the normalisation constant, and the weight decays exponentially with the squared $\ell_2$ distance between local patches $P(\mathbf{p})$ and $P(\mathbf{q})$ of size $p \times p$:

$$
w(\mathbf{p}, \mathbf{q}) = \exp\!\left(-\frac{\|P(\mathbf{p}) - P(\mathbf{q})\|_{2}^2}{h^2}\right)
$$

The parameter $h$ controls filtering strength: large $h$ produces heavy smoothing, small $h$ preserves more detail. Here, $p = 7$ (template window), search window $= 21 \times 21$, and $h = 10$.

NLM preserves edges and text strokes far better than Gaussian or median filtering, because the weights are patch-based rather than purely proximity-based: a patch on the same text stroke elsewhere in the image receives a high weight regardless of its spatial distance, so the filter averages consistent stroke-like neighbourhoods and suppresses isolated noise pixels.

### 1.3 Otsu's Global Thresholding

**Binarisation** converts the grayscale image $g[m,n] \in [0, 255]$ into a binary image $b[m,n] \in \{0, 255\}$ by comparing each pixel to a global threshold $T$:

$$
b[m, n] = \begin{cases} 255 & g[m,n] \geq T \\ 0 & g[m,n] < T \end{cases}
$$

**Otsu's method** (Otsu, 1979) finds the threshold $T^*$ that **maximises the inter-class variance** between the foreground (text) and background pixel populations:

$$
T^* = \arg\max_{T \in \{0,\ldots,255\}} \;\sigma_B^2(T)
$$

where:

$$
\sigma_B^2(T) = \omega_0(T)\,\omega_1(T)\,\left[\mu_0(T) - \mu_1(T)\right]^2
$$

Here, $\omega_0(T) = \sum_{k=0}^{T} p(k)$ and $\omega_1(T) = \sum_{k=T+1}^{255} p(k)$ are the cumulative histogram weights (class probabilities) below and above $T$, $p(k) = N_k / (WH)$ is the normalised histogram, and $\mu_0(T) = \frac{1}{\omega_0} \sum_{k=0}^{T} k\, p(k)$, $\mu_1(T) = \frac{1}{\omega_1} \sum_{k=T+1}^{255} k\, p(k)$ are the class means. Maximising $\sigma_B^2$ is equivalent to minimising the total **intra-class variance** $\sigma_W^2 = \omega_0 \sigma_0^2 + \omega_1 \sigma_1^2$.

**Efficient computation.** Rather than re-evaluating $\sigma_B^2$ from scratch for each candidate $T$, all quantities $\omega_0, \omega_1, \mu_0, \mu_1$ are updated incrementally as $T$ sweeps from 0 to 255, so the whole optimisation runs in $O(256)$ time using only the histogram — not the image itself.

Otsu's method implicitly assumes that the grayscale histogram is **bimodal** — one mode for background pixels, one for foreground (text) pixels. It performs well on uniformly-lit, high-contrast documents but degrades on images with uneven illumination, where no single global threshold can separate text from background everywhere.

### 1.4 Adaptive Gaussian Thresholding

For documents with **uneven illumination** or spatially varying contrast (scanned pages, photos of books), a global threshold fails because the optimal threshold value changes across the image. **Adaptive thresholding** addresses this by computing a local threshold $T[m,n]$ for each pixel independently:

$$
b[m, n] = \begin{cases} 255 & g[m,n] \geq T[m,n] - C \\ 0 & g[m,n] < T[m,n] - C \end{cases}
$$

In **adaptive Gaussian thresholding**, the local threshold $T[m,n]$ is the **Gaussian-weighted local mean** of pixel intensities within a $B \times B$ neighbourhood centred on $(m, n)$:

$$
T[m, n] = \sum_{(i,j) \in \mathcal{N}_B} g[m+i,\, n+j]\; G_\sigma(i, j), \quad G_\sigma(i,j) = \frac{e^{-\frac{i^2+j^2}{2\sigma^2}}}{\sum_{(i,j)} e^{-\frac{i^2+j^2}{2\sigma^2}}}
$$

where $G_\sigma$ is a normalised 2D Gaussian kernel (the normalisation ensures the weights sum to 1, so $T[m,n]$ is a genuine weighted average). The standard deviation $\sigma$ is chosen such that the Gaussian covers most of the $B \times B$ window.

The constant $C$ (here $C = 11$) is subtracted from the local mean before comparison, shifting the decision boundary downward to reduce false positives on slowly varying backgrounds. The block size $B = 31$ (automatically reduced to 15 for small images) must be odd to have a well-defined centre pixel.

The key advantage over Otsu is locality: the threshold adapts to illumination gradients, shadow boundaries, and paper curvature. The trade-off is sensitivity to $B$ and $C$: if $B$ is too small, noise dominates the local estimate; if $B$ is too large, the method degenerates toward global thresholding.

### 1.5 Polarity Correction

OCR engines such as Tesseract are designed to work on **black text on a white background** (text pixels $= 0$, background $= 255$). Mathematical morphology, however, conventionally defines the foreground as the bright structure (value 255), and OpenCV's morphological operators follow this convention: erosion shrinks bright regions, dilation expands them. After thresholding, the polarity of the binary image $bw$ is therefore checked and corrected automatically so that text = 0 and background = 255, matching the Tesseract convention. The morphological operations in Section 1.6 then work on the inverted foreground layer $fg = 255 - bw$ (text = 255), consistent with the standard definition.

The check samples the **mean value of the border pixels** (the four outer edges of the image). For a document with a white background, the border is almost entirely background — so its mean should be close to 255. If the mean is below 127, the image has inverted polarity (white text on black background) and is flipped by bitwise inversion:

$$
b[m, n] \leftarrow 255 - b[m, n]
$$

This heuristic is robust for most document images, where the border region rarely contains dense text.

### 1.6 Mathematical Morphology

**Mathematical morphology** provides a set of non-linear operators that modify the shape and connectivity of binary regions based on a **structuring element** $K$ — a small binary mask that defines the neighbourhood shape. Here $K$ is a $2 \times 2$ square of ones. All operations are applied to the foreground layer $fg = 255 - bw$ (text pixels at value 255, background at 0), following the standard morphological convention in which bright structures are the object of interest.

**Erosion** retains a foreground pixel only if $K$, placed at that pixel's position, is entirely covered by other foreground pixels:

$$
(b \ominus K)[m,n] = \min_{(i,j) \in K} b[m+i,\, n+j]
$$

For binary images this is a logical AND over the $K$-neighbourhood. Erosion shrinks all foreground regions: thick strokes become thinner, and small isolated blobs smaller than $K$ disappear entirely. Applied to text, it thins strokes and can break spurious connections between touching characters.

**Dilation** sets a pixel to foreground if $K$ placed at that position overlaps at least one foreground pixel:

$$
(b \oplus K)[m,n] = \max_{(i,j) \in K} b[m+i,\, n+j]
$$

For binary images this is a logical OR over the $K$-neighbourhood. Dilation expands all foreground regions and fills small holes. Applied to text, it thickens strokes and can close small gaps within characters caused by noise or ink dropout.

**Opening** ($b \ominus K \oplus K$, i.e. erosion followed by dilation with the same $K$) removes small foreground structures (noise specks, fine artefacts) whose size is smaller than $K$, while approximately preserving the shape and size of larger structures. The key property is that opening is **idempotent** and **anti-extensive**: the result is always a subset of the input.

**Closing** ($b \oplus K \ominus K$, i.e. dilation followed by erosion) fills small holes and thin gaps in foreground regions, useful for reconnecting broken strokes in degraded documents. Closing is **idempotent** and **extensive**: the result always contains the input.

The choice of operation should be guided by the nature of the degradation: opening for images with speckle noise or scattered ink particles; closing for images with ink dropout or faded characters; dilation/erosion for adjusting stroke width to match the expected weight of a recognition engine.

---

## 2. Connected Component Analysis for Character Segmentation

Before recognition, individual characters must be **isolated** as separate image regions. The standard approach in classical OCR is **Connected Component Analysis (CCA)**, which partitions the foreground pixel set into maximal groups of mutually connected pixels.

Two foreground pixels are **8-connected** if they can be reached from each other by a chain of steps to immediately adjacent pixels, where adjacency includes both edge-sharing and corner-sharing neighbours:

$$
\mathcal{N}_8(m,n) = \{(m+i, n+j) \;:\; i, j \in \{-1,0,1\},\; (i,j) \neq (0,0)\}
$$

This gives each pixel up to 8 neighbours. 8-connectivity is preferred over 4-connectivity for text because diagonal strokes (e.g. in `A`, `V`, `X`) form connected paths only under 8-connectivity.

**Algorithm.** CCA is computed in two passes over the binary image using a union-find (disjoint-set) data structure:
- **Pass 1 (labelling).** Scan the image top-to-bottom, left-to-right. Assign a provisional label to each foreground pixel based on its already-visited neighbours, merging label equivalences into the union-find structure.
- **Pass 2 (resolution).** Replace each provisional label with the canonical root of its equivalence class, producing a final label map.

The output is, for each connected component $c$: a unique integer label, its **bounding box** $(x_c, y_c, w_c, h_c)$ (top-left corner, width, height), and its **area** $A_c$ (number of foreground pixels). Complexity is $O(WH \cdot \alpha(WH))$ where $\alpha$ is the inverse Ackermann function — effectively $O(WH)$.

**Filtering.** Not every connected component corresponds to a character. The following criteria are applied to discard non-character components:

- $A_c \geq A_\text{min}$: removes noise specks (default $A_\text{min} = 35$ pixels).
- $w_c \geq 3$ and $h_c \geq 5$: removes degenerate components too small to represent any character stroke.
- $A_c \leq 0.5 \cdot W \cdot H$: removes near-image-filling blobs (background floods, scanning border artefacts).
- $w_c \leq 0.95 \cdot W$ and $h_c \leq 0.95 \cdot H$: removes components spanning almost the entire image.

After filtering, the surviving bounding boxes are candidate character regions, passed to the recognition step.

---

## 3. Template Matching OCR

Template matching is a **non-parametric**, learning-free recognition approach. Each candidate character crop extracted by CCA is compared against a pre-built library of synthetic reference images rendered from known fonts, and the closest match determines the recognised character.

### 3.1 End-to-End Pipeline Overview

It is important to understand the full sequence of operations before diving into each step:

1. **Pre-processing** (Section 1): the input image is resized, denoised, binarised, polarity-corrected, and morphologically refined, yielding a clean binary foreground image $fg$.
2. **CCA and filtering** (Section 2): $fg$ is analysed to extract a set of bounding boxes $\{(x_c, y_c, w_c, h_c)\}$, one per candidate character.
3. **Template library construction** (Section 3.2): a library of normalised reference vectors $\{\hat{\mathbf{v}}_c\}$ is built once (and cached) from programmatically rendered characters.
4. **Per-character recognition** (Section 3.3): for each bounding box, the corresponding foreground crop is extracted, normalised to the same canonical form as the templates, and matched against the library by cosine similarity.
5. **Spatial reconstruction** (Sections 3.4–3.5): the recognised characters are grouped into lines by vertical proximity, then word spaces are inferred from inter-character gaps, reconstructing the full text layout.

### 3.2 Template Generation and Normalisation

**Template generation.** Templates are rendered programmatically using five OpenCV raster fonts (SIMPLEX, PLAIN, DUPLEX, COMPLEX, TRIPLEX) at two stroke thicknesses (1 and 2 pixels), yielding **10 rendered versions per character**. Each character is drawn on a $96 \times 96$ canvas centred both horizontally and vertically.

The use of multiple font styles increases robustness: a sans-serif input character may match a SIMPLEX template while a bolder input may match a TRIPLEX one. Because both the templates and input crops will be normalised to the same canonical form (described below), font differences affect only the overall shape, not scale or aspect ratio.

**Normalisation procedure.** The same four-step procedure is applied to both each rendered template and each input character crop before any comparison:

1. **Tight crop.** Find the bounding box of all foreground pixels and discard the surrounding whitespace. Formally, let $\mathcal{F} = \{(m,n) : fg[m,n] > 0\}$; the tight crop is $fg[y_\min:y_\max+1,\, x_\min:x_\max+1]$.

2. **Square padding.** Let $h, w$ be the height and width of the tight crop. Place it centred inside a square canvas of side $s = \max(h, w)$, padding with zeros. This step decouples aspect ratio from scale: a tall narrow character like `I` and a wide character like `W` both fill their respective squares proportionally.

3. **Resize to $64 \times 64$.** Resample the square to $64 \times 64$ pixels using **area interpolation** (INTER_AREA). Area interpolation computes the output pixel value as the average of all input pixels that fall within the corresponding area in the source image, which is the optimal anti-aliasing filter for downsampling — it prevents thin strokes from disappearing and avoids Moiré artefacts.

4. **Re-binarise.** Apply a threshold of 0 (any non-zero pixel becomes 255) to remove intermediate grey values introduced by the area resampling. This restores a clean binary image.

After normalisation, every character — whether from the template library or from the input — is represented as a $64 \times 64$ binary image.

### 3.3 Cosine Similarity as a Recognition Metric

**Vectorisation.** Each normalised $64 \times 64$ binary image is flattened row-by-row into a vector $\mathbf{v} \in \{0, 255\}^{4096}$ and then **$\ell_2$-normalised**:

$$
\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}, \quad \|\hat{\mathbf{v}}\|_2 = 1
$$

Geometrically, $\hat{\mathbf{v}}$ is a point on the unit hypersphere in $\mathbb{R}^{4096}$.

**Recognition.** The recognised character is the one whose template vector forms the smallest angle with the input vector, i.e. maximises the dot product (cosine):

$$
\hat{c} = \arg\max_{c} \;\hat{\mathbf{v}}_\text{input} \cdot \hat{\mathbf{v}}_c = \cos\theta_{c}
$$

For two unit vectors, $\hat{\mathbf{v}}_\text{input} \cdot \hat{\mathbf{v}}_c = \cos\theta \in [-1, 1]$, where $\theta$ is the angle between them. Since both are non-negative binary images (rescaled to $[0,1]$ for intuition), the dot product is actually:

$$
\hat{\mathbf{v}}_\text{input} \cdot \hat{\mathbf{v}}_c = \frac{\sum_{k} v_k^{(\text{input})} \cdot v_k^{(c)}}{\|\mathbf{v}^{(\text{input})}\|_2 \cdot \|\mathbf{v}^{(c)}\|_2}
$$

The numerator counts the **co-active pixels** — positions where both the input and the template have foreground — normalised by the geometric mean of total foreground counts. A score of 1 means perfect pixel-for-pixel overlap; a score of 0 means the two shapes share no foreground pixel positions at all.

**Why cosine and not Euclidean distance?** Euclidean distance $\|\mathbf{v}^{(\text{input})} - \mathbf{v}^{(c)}\|_2$ depends on the total number of foreground pixels in each image: a thin-stroked `A` and a bold `A` can be far apart in Euclidean space even though they have the same shape. Cosine similarity is insensitive to this **density factor** because $\ell_2$-normalisation removes it. Two images with the same shape but different stroke widths lie at the same angle in feature space, so their cosine similarity is high.

This measure is algebraically equivalent to the **normalised cross-correlation** of two binary images evaluated at zero spatial lag (i.e. globally, without spatial search), a classical similarity measure in image analysis.

### 3.4 Line Grouping by Vertical Proximity

Characters in the same text line share approximately the same vertical position. The bounding boxes from CCA are grouped into text lines using a **greedy proximity algorithm**:

1. Compute the **median character height** $\bar{h} = \text{median}\{h_c\}$ across all surviving bounding boxes, as a scale-robust reference. The median is used rather than the mean to avoid distortion by a few very tall (e.g. brackets) or very short (e.g. punctuation) components.

2. Sort all bounding boxes by their vertical centroid $c_y^{(k)} = y_k + h_k / 2$ in ascending order.

3. Maintain a list of open lines, each characterised by its **running mean centroid** $\bar{c}_y^\text{line}$. For each box (in sorted order):
   - Compute $\bar{c}_y^\text{line}$ for each existing line as the mean of the vertical centroids of all boxes already assigned to that line.
   - If $|c_y^{(k)} - \bar{c}_y^\text{line}| \leq 0.7\bar{h}$ for some existing line, assign the box to that line and update its running mean centroid.
   - Otherwise, open a new line containing only this box.

4. Within each line, sort boxes left-to-right by $x_k$.

5. Sort lines top-to-bottom by the mean $y$-coordinate of their boxes.

The threshold $0.7\bar{h}$ is a scale-normalised heuristic that tolerates moderate vertical misalignment (descenders, subscripts, slight tilt) while correctly separating lines that are roughly one character height apart.

### 3.5 Word Spacing from Inter-Character Gap

Within each line, consecutive characters are separated by a gap. To decide whether a gap represents normal inter-glyph spacing or a word boundary, the gap is compared to the **median character width** $\bar{w}$ of the line:

$$
\text{gap}_k = x_{k+1} - (x_k + w_k)
$$

where $x_k + w_k$ is the right edge of character $k$ and $x_{k+1}$ is the left edge of character $k+1$. If $\text{gap}_k > 1.3\,\bar{w}$, a space is inserted between the two recognised glyphs. The threshold 1.3 is a scale-normalised heuristic: typical inter-glyph spacing in proportional fonts is 0–0.3 character widths, while inter-word spacing is typically 0.5–1.5 character widths depending on justification.

---

## 4. Seven-Segment Display OCR

Seven-segment displays, found on digital clocks, multimeters, and industrial panels, present a highly constrained OCR problem: the alphabet is exactly the ten digits $\{0, \ldots, 9\}$, and each digit is encoded by the activation state of exactly **seven fixed-position segments**. This structural prior enables a reliable, model-free decoder that requires no training data.

### 4.1 Segment Layout and Encoding

A standard seven-segment display has the following geometry:

```
 _
|_|
|_|
```

More precisely, the seven segments are labelled by index and positioned as follows on a normalised $100 \times 200$ canvas (width × height):

```
    ┌──────────── seg 0 (top) ────────────┐
    │  x: 20–80,  y: 0–22                │
    └────────────────────────────────────┘
┌── seg 5 ──┐                  ┌── seg 1 ──┐
│ upper-left│                  │upper-right│
│x:0–25     │                  │x:75–100   │
│y:20–95    │                  │y:20–95    │
└───────────┘                  └───────────┘
    ┌──────────── seg 6 (mid) ────────────┐
    │  x: 20–80,  y: 88–112              │
    └────────────────────────────────────┘
┌── seg 4 ──┐                  ┌── seg 2 ──┐
│ lower-left│                  │lower-right│
│x:0–25     │                  │x:75–100   │
│y:105–180  │                  │y:105–180  │
└───────────┘                  └───────────┘
    ┌──────────── seg 3 (bot) ────────────┐
    │  x: 20–80,  y: 178–200             │
    └────────────────────────────────────┘
```

The **canonical encoding** of each digit as a binary tuple $(s_0, s_1, s_2, s_3, s_4, s_5, s_6)$ is:

| Digit | $s_0$ | $s_1$ | $s_2$ | $s_3$ | $s_4$ | $s_5$ | $s_6$ | Visual |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 0 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | All except middle |
| 1 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | Right column only |
| 2 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | Top, upper-right, mid, lower-left, bottom |
| 3 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | All except left column |
| 4 | 0 | 1 | 1 | 0 | 0 | 1 | 1 | Upper-right, upper-left, mid, lower-right |
| 5 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | Top, upper-left, mid, lower-right, bottom |
| 6 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | All except upper-right |
| 7 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | Top and right column |
| 8 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | All segments |
| 9 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | All except lower-left |

This lookup table is the core of the decoder: it maps every valid 7-bit pattern to its digit.

### 4.2 Digit Localisation by Column Projection

Individual digit regions are identified using **column projection profiling** — a classical technique in document layout analysis. For a binary foreground image $b[m,n]$ of height $H$ and width $W$, the column projection sums the foreground pixel count of each column:

$$
P[n] = \sum_{m=0}^{H-1} \mathbf{1}[b[m, n] > 0], \quad n = 0, \ldots, W-1
$$

A column $n$ is declared **active** (containing ink) if $P[n]$ exceeds an adaptive threshold:

$$
\tau = \max(2,\; 0.02 \cdot H)
$$

which scales with image height to remain meaningful across different resolutions (a column with only 2% of rows containing ink is considered active).

**Run detection and merging.** Scan $P$ left-to-right to identify maximal contiguous runs of active columns. Then merge any two runs separated by a gap $\leq \Delta_\text{max} = \max(2,\; 0.003 \cdot W)$ pixels. This merging step is necessary because some digits (e.g. `1`, `4`) have internal vertical gaps in their column projection.

**Vertical extent.** For each surviving run $[x_1, x_2]$, extract the image strip $b[:, x_1:x_2+1]$ and find the first and last rows containing at least one foreground pixel:

$$
y_\text{top} = \min\{m : \exists\, n \in [x_1, x_2],\; b[m,n] > 0\}, \quad
y_\text{bot} = \max\{m : \exists\, n \in [x_1, x_2],\; b[m,n] > 0\}
$$

The digit ROI is then $b[y_\text{top}:y_\text{bot}+1,\; x_1:x_2+1]$. ROIs with width $< 5$ or height $< 10$ pixels are discarded as artefacts.

### 4.3 Segment Activation by Area Ratio

Each digit ROI is **normalised to $100 \times 200$ pixels** (width × height) using nearest-neighbour interpolation, which preserves the sharpness of binary edges without introducing anti-aliasing grey values.

For each of the seven segment boxes defined in Section 4.1, the **activation ratio** $r_i$ measures the proportion of foreground pixels within that box's sub-region of the normalised ROI:

$$
r_i = \frac{\#\{(m,n) \in \text{seg}_i : b[m,n] > 0\}}{|\text{seg}_i|}
$$

where $|\text{seg}_i| = (x_\text{max} - x_\text{min}) \times (y_\text{max} - y_\text{min})$ is the total area of the segment box. A segment is declared **active** ($s_i = 1$) if $r_i \geq \tau_\text{seg}$, otherwise inactive ($s_i = 0$):

$$
s_i = \mathbf{1}[r_i \geq \tau_\text{seg}]
$$

The threshold $\tau_\text{seg}$ (default 0.20) is user-adjustable. A value of 0.20 means the segment box must be at least 20% filled with foreground pixels to be considered active, which is robust to minor noise or ink fade. The seven decisions produce the observed binary tuple $\mathbf{s} = (s_0, s_1, \ldots, s_6) \in \{0,1\}^7$.

### 4.4 Hamming-Distance Nearest-Neighbour Decoding

**Exact lookup.** If the observed tuple $\mathbf{s}$ matches one of the ten canonical encodings in the lookup table (Section 4.1), the corresponding digit is returned immediately.

**Approximate decoding.** When noise, partial occlusion, or binarisation artefacts cause one or a few segments to be wrongly classified, $\mathbf{s}$ may not appear in the table. In this case, the system falls back to **nearest-neighbour decoding in Hamming space**: find the canonical digit whose encoding differs from $\mathbf{s}$ in the fewest bit positions:

$$
\hat{d} = \arg\min_{d \in \{0,\ldots,9\}} \;d_H(\mathbf{s},\, \mathbf{s}^{(d)}), \quad d_H(\mathbf{s},\, \mathbf{s}^{(d)}) = \sum_{i=0}^{6} \mathbf{1}\left[s_i \neq s_i^{(d)}\right]
$$

**Confidence threshold.** If the minimum Hamming distance exceeds 2, the digit is returned as `?`. The threshold $d_H > 2$ is a practical heuristic rather than a consequence of an error-correcting-code guarantee. In fact, the ten canonical seven-segment codes do **not** form a code with minimum Hamming distance 2: several pairs of digits differ in only one segment position (for example, 1 and 7 differ only in the top segment $s_0$; 0 and 8 differ only in the middle segment $s_6$; 3 and 9 differ only in $s_4$). A single-bit segment error can therefore produce a pattern that exactly matches a different valid digit, making it undetectable. The threshold is instead motivated empirically: real noise and binarisation artefacts rarely flip more than two segment decisions simultaneously, so requiring $d_H \leq 2$ for acceptance captures the vast majority of recoverable readings while rejecting patterns too corrupted to decode reliably.

---

## 5. Tesseract OCR

Tesseract is one of the oldest and most widely deployed open-source OCR engines, originally developed at Hewlett-Packard in the 1980s and now maintained by Google. Since version 4, its recognition core has been entirely rebuilt around a deep **Long Short-Term Memory (LSTM)** network.

### 5.1 Historical Context: from Heuristics to LSTM

The original Tesseract (versions 1–3) used a multi-stage classical pipeline: adaptive thresholding, baseline fitting, word segmentation, and a character classifier based on hand-engineered features (outline features, moment features). While effective for clean typeset text, it was brittle on handwritten, distorted, or low-resolution documents.

Tesseract 4 replaced the character classifier with a **sequence-to-sequence LSTM** that processes entire text lines rather than isolated characters, dramatically improving robustness to irregular spacing, connected scripts, and degraded input.

### 5.2 The Tesseract 4/5 LSTM Pipeline

The recognition pipeline proceeds through the following stages:

**Layout analysis.** The input image is segmented into regions (columns, blocks, paragraphs, lines) using a connected-component-based page layout analysis algorithm. The output is a reading-order sequence of text line images.

**Line normalisation.** Each text line image is normalised to a fixed height (typically 48 pixels) while preserving the aspect ratio. Baseline detection aligns all characters to a common reference line, removing vertical variation due to descenders and ascenders.

**LSTM recognition.** The normalised line image is processed column-by-column by a bidirectional LSTM. At each time step $t$, the LSTM receives a vertical slice of the line image as input and produces a probability distribution over the character vocabulary plus a special blank token. Formally, the LSTM computes:

$$
\mathbf{h}_t = \text{LSTM}(\mathbf{x}_t,\, \mathbf{h}_{t-1})
$$

$$
P(c \mid t) = \text{softmax}(W\,\mathbf{h}_t + \mathbf{b})
$$

The **bidirectional** architecture processes the line in both left-to-right and right-to-left directions, allowing each output to incorporate context from both preceding and following characters.

**CTC decoding.** The sequence of per-column softmax distributions is decoded using **Connectionist Temporal Classification (CTC)** — detailed in Section 6.3 — which collapses repeated outputs and removes blank tokens to produce the final character sequence.

**Language model post-processing.** Tesseract optionally applies a character $n$-gram language model and a word dictionary to re-rank the CTC output and correct implausible character sequences. This is where multi-language support is activated: each language contributes its own trained LSTM weights and its own word list.

### 5.3 Page Segmentation Modes (PSM)

The **Page Segmentation Mode (PSM)** controls how Tesseract analyses the spatial layout of text before feeding lines to the LSTM. The modes available in this app are:

| PSM | Description |
|:---:|:---|
| 3 | Fully automatic page segmentation, but no OSD (default) |
| 4 | Assume a single column of text of variable sizes |
| 6 | Assume a single uniform block of text |
| 7 | Treat the image as a single text line |
| 8 | Treat the image as a single word |
| 11 | Sparse text — find as much text as possible in no particular order |
| 13 | Raw line — treat the image as a single text line, bypassing hacks |

Choosing the correct PSM is critical for performance. For a pre-cropped single line, PSM 7 or 13 avoids unnecessary layout analysis overhead and prevents Tesseract from mis-segmenting the line into multiple blocks. For a full document page, PSM 3 or 4 enables proper column and paragraph detection.

### 5.4 Multi-Language Support

Tesseract stores its LSTM weights and language model in **traineddata files**, one per language, following the ISO 639-2 naming convention (e.g. `eng`, `fra`, `deu`). Multiple languages can be loaded simultaneously by joining their codes with `+` (e.g. `eng+fra`), which causes Tesseract to use all loaded character sets and language models jointly. This is useful for multilingual documents or images containing text in mixed scripts.

---

## 6. EasyOCR: CRAFT Detection and CRNN Recognition

EasyOCR (Jaided AI, 2020) is a modern end-to-end OCR system that decomposes the problem into two sequential deep learning stages: **text region detection** using CRAFT and **text recognition** using a CRNN with CTC decoding.

### 6.1 CRAFT Text Region Detection

**CRAFT** (Character Region Awareness For Text detection, Baek et al., 2019) is a fully convolutional network based on the VGG-16 backbone with a feature pyramid decoder. Rather than predicting rectangular word bounding boxes directly, CRAFT predicts two **score maps** at each pixel:

- **Region score** $s_r[m,n] \in [0,1]$: probability that pixel $(m,n)$ is at the centre of a character.
- **Affinity score** $s_a[m,n] \in [0,1]$: probability that pixel $(m,n)$ is at the centre of the space between two adjacent characters.

These score maps are generated by regressing to Gaussian heatmaps centred on ground-truth character bounding boxes:

$$
G[m, n] = \exp\!\left(-\frac{(m - m_c)^2 + (n - n_c)^2}{2\sigma^2}\right)
$$

The use of Gaussian targets (rather than hard binary masks) provides a smooth supervision signal and makes the predictions robust to slight localisation errors.

After inference, the score maps are **thresholded and post-processed** using connected component analysis on the joint region score map. The resulting character-level regions are linked into word-level boxes by tracing connected components in the affinity score map. This two-level representation gives CRAFT a key advantage over word-level detectors: it generalises to **arbitrary-shaped text** (curved, rotated, perspective-distorted) because the character-level heatmaps are locally aligned to individual characters rather than constrained to axis-aligned word rectangles. EasyOCR exposes these detections as **quadrilateral bounding polygons** rather than axis-aligned boxes.

### 6.2 CRNN Sequence Recognition

Each detected text region is rectified (dewarped to a horizontal strip) and passed to a **CRNN** (Convolutional Recurrent Neural Network, Shi et al., 2016) for recognition. The CRNN architecture is composed of three stages:

**Convolutional feature extractor.** A standard CNN (VGG-like stack of convolution and pooling layers) processes the line image and produces a sequence of feature vectors $\mathbf{f}_1, \mathbf{f}_2, \ldots, \mathbf{f}_T$, where $T$ is the width of the feature map (proportional to the text line width). Each $\mathbf{f}_t$ is a column-wise summary of local visual features at horizontal position $t$.

**Bidirectional LSTM.** The feature sequence is processed by a stack of bidirectional LSTM layers, which model the sequential dependencies between character features:

$$
\mathbf{h}_t = [\overrightarrow{\text{LSTM}}(\mathbf{f}_t,\, \overrightarrow{\mathbf{h}}_{t-1});\; \overleftarrow{\text{LSTM}}(\mathbf{f}_t,\, \overleftarrow{\mathbf{h}}_{t+1})]
$$

The forward pass captures left-to-right context (what came before) and the backward pass captures right-to-left context (what comes after), so each output $\mathbf{h}_t$ encodes the full bidirectional context of the image around position $t$.

**Linear projection and softmax.** A linear layer maps each $\mathbf{h}_t$ to a probability distribution over the $|\Sigma| + 1$ output classes (the character vocabulary $\Sigma$ plus a blank token $\epsilon$):

$$
P(c \mid t) = \text{softmax}(W\,\mathbf{h}_t + \mathbf{b}), \quad c \in \Sigma \cup \{\epsilon\}
$$

### 6.3 Connectionist Temporal Classification (CTC)

The CRNN produces a probability distribution at each of the $T$ time steps, yielding a **matrix of posterior probabilities** $P \in \mathbb{R}^{T \times (|\Sigma|+1)}$. The challenge is to decode this matrix into a character string of unknown length $L \leq T$, without knowing the alignment between time steps and characters.

**CTC** (Graves et al., 2006) solves this by defining a many-to-one mapping $\mathcal{B}$ from **paths** $\pi \in (\Sigma \cup \{\epsilon\})^T$ to **label sequences** $\mathbf{l} \in \Sigma^*$. The mapping $\mathcal{B}$ first merges consecutive repeated labels, then removes all blank tokens:

$$
\mathcal{B}(\pi) = \text{remove\_blanks}\!\left(\text{merge\_repeats}(\pi)\right)
$$

For example, $\mathcal{B}(\texttt{a, a, }\epsilon\texttt{, b, }\epsilon\texttt{, b}) = \texttt{ab}$, while $\mathcal{B}(\texttt{a, }\epsilon\texttt{, a, b, b}) = \texttt{aab}$ (the blank separates the two `a`s, preventing their merger).

The probability of label sequence $\mathbf{l}$ under the CTC model is the sum over all paths that collapse to $\mathbf{l}$:

$$
P(\mathbf{l} \mid \mathbf{x}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{l})} \prod_{t=1}^{T} P(\pi_t \mid t)
$$

This sum is computed efficiently during training via the **forward-backward algorithm** on the CTC lattice. At inference, the **greedy decoder** simply takes the most likely label at each time step:

$$
\hat{\pi}_t = \arg\max_c P(c \mid t)
$$

and applies $\mathcal{B}$. The greedy decoder is not globally optimal but is fast and performs well in practice when the LSTM produces confident, well-peaked posterior distributions.

CTC has three key properties that make it ideal for text recognition. First, it requires **no pre-segmentation** of the input into characters — the alignment is inferred implicitly during training. Second, it handles **variable-length outputs** from fixed-length feature sequences naturally. Third, the blank token allows the model to express **uncertainty** about character boundaries: if the network is unsure whether a time step belongs to a character or a gap, it can output the blank rather than committing to an incorrect character.

---

## References

- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.
- Buades, A., Coll, B., & Morel, J.-M. (2005). A non-local algorithm for image denoising. *CVPR*, 2, 60–65.
- Keys, R. G. (1981). Cubic convolution interpolation for digital image processing. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 29(6), 1153–1160.
- Baek, Y., Lee, B., Han, D., Yun, S., & Lee, H. (2019). Character Region Awareness for Text Detection. *CVPR 2019*.
- Shi, B., Bai, X., & Yao, C. (2016). An End-to-End Trainable Neural Network for Image-based Sequence Recognition. *IEEE TPAMI*, 39(11), 2298–2304.
- Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist Temporal Classification: Labelling unsegmented sequence data with recurrent neural networks. *ICML 2006*.
- Smith, R. (2007). An Overview of the Tesseract OCR Engine. *ICDAR 2007*.
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press.
