---
title: "EMG Signal Cleaning & Ratio Normalization — Step-by-Step Math & Worked Example"
parent: "[[Aura_EMG_Knowledge_Base]]"
tags:
  - emg
  - signal-processing
  - math
  - worked-example
  - obsidian
---

> [!info] Consolidated Into Masterbook
> All contents of this note have been merged into our unified single-file Obsidian Masterbook: **[[Aura_EMG_Complete_Study_Masterbook]]**.

# EMG Signal Cleaning & Ratio Normalization — Step-by-Step Worked Example

> [!abstract] Goal of This Walkthrough
> Trace **one concrete 1.4-second window** through all **6 mathematical steps**—comparing **Person A** (dry skin, `1x` gain) and **Person B** (sweaty skin, `10x` gain, `+200,000` DC offset, steep ramp, and wall-socket hum) performing the **exact same gesture**—and watch their numbers converge to the **exact same feature values**!

---

## 0. Complete Symbol Glossary & Where Every Number Comes From

### A. Plain-English Meaning of Every Symbol Used

| Symbol | Plain-English Meaning | Example in Our Data |
| :--- | :--- | :--- |
| **$\mathbf{X} \in \mathbb{R}^{N \times 8}$** | One 1.4-second window table: $N$ time rows $\times$ 8 EMG columns | $320\text{ rows} \times 8\text{ cols}$ (`ch1..ch8`) |
| **$N$** | Total number of time rows in that 1.4-second window | $\approx 320$ rows (`5` in our toy example) |
| **$t$** | Row index / time tick inside the window | $t = 0, 1, 2, 3, 4$ |
| **$c$** | Which electrode column we are looking at (`1` to `8`) | $c=1 \rightarrow$ `ch1`, $c=4 \rightarrow$ `ch4` |
| **$x_c(t)$** | Value of column `c` at row `t` | `ch4` at row `0` = `+203,811` |
| **$\alpha_{\text{user}}$** | Unknown skin-thickness / sweat multiplier for that person | `1x` (dry/thin) vs. `10x` (sweaty/strong) |
| **$\hat{a}_c + \hat{b}_c t$** | Best-fit straight line for column `c`: $\hat{a}_c$ = starting height, $\hat{b}_c$ = slope per row | `200,160 + 1,000·t` |
| **$\mathcal{H}_{\text{HP}}, \mathcal{H}_{\text{Notch}}$** | Digital frequency filters (`HP` = removes slow `<20 Hz`; `Notch` = removes `43–57 Hz`) | Built with `scipy.signal.butter` |
| **$x_c^{(1)}, x_c^{(2)}, x_c^{(3)}, x_c^{(4)}$** | Column `c` after Step 1, Step 2, Step 3, and Step 4 cleaning | Intermediate cleaned signals |
| **$\text{RMS}_c$** | Root Mean Square of column `c` (average wave strength/energy) | Always $\ge 0$ |
| **$\text{WL}_c$** | Waveform Length of column `c` (average vertical jump between consecutive rows) | Measures energy $\times$ speed |

---

### B. Why Did We Choose Those Specific Numbers for Person B? (Real Dataset Match!)

Every single term in Person B (`10x skin gain`, `+200,000 DC offset`, `+1,000·t ramp`, `±500 shared 50 Hz hum`) comes directly from **real measurements we observed in our EDA**:

| Term in Person B | Real-World Cause | Exact Value Observed in Our Real Data |
| :--- | :--- | :--- |
| **`10x` skin gain** ($\alpha_{\text{user}} = 10$) | Person B has thinner/sweatier skin or stronger muscle contraction than Person A. | **Fig 02 Panel A:** `train_9` (`~13`) vs. `train_16` (`~190`) and `test_2` (`~13`) vs. `test_5` (`~125`) — a real **10x–15x** gap! |
| **`+200,000` DC offset** | Static battery / electrode contact voltage sitting on the pin before any movement. | **EDA Cell 1 (`train_1.xlsx`):** Raw `ch4` starts at **`+203,811.41`** (`ch1` at `-21,825.13`)! |
| **`+1,000·t` capacitive ramp** | Skin-electrode capacitance slowly charging up over the 1.4s window (`slope × time`). | **Fig 01 Panel A1:** Even after mean-centering, `ch4` climbs diagonally from **`-2,000` to `+2,000`** (`~1,000` per step in our 5-tick toy example). |
| **`±500` shared 50 Hz hum** | Wall-socket AC electricity (`50 Hz`) picked up by the user's body across all 8 pins at once. | **Fig 01 Panels B2 & C1:** Oscillates `±120` continuously during `REST` (`86.8%` of post-HP energy!). |

---

## Setup: Raw Window $\mathbf{X} \in \mathbb{R}^{N \times 8}$

Inside one 1.4s window ($N \approx 320$ rows, here simplified to $N = 5$ time ticks $t \in \{0, 1, 2, 3, 4\}$ across electrodes `ch1` and `ch4` out of `ch1..ch8`):

* **Person A (`1x` skin gain, clean baseline):**
  * `ch1`: $[+10, -20, +30, -10, +20]$
  * `ch4`: $[+20, -40, +60, -20, +40]$ *(2x louder than `ch1`)*

* **Person B (`10x` skin gain + `+200,000` DC offset + `+1,000·t` capacitive ramp + `+500` shared 50 Hz hum):**
  * Suppose at ticks $t = 0..4$, the ramp is $[0, 1000, 2000, 3000, 4000]$ and shared 50 Hz room hum (hitting all 8 channels equally) is $[+500, -500, +500, -500, +500]$:
  * `ch1` raw: $[200600, 200300, 202800, 202400, 204700]$
  * `ch4` raw: $[200700, 200100, 203100, 202300, 204900]$

> [!warning] Look at the Raw Numbers Before Cleaning
> Person A sits around **`±30`**, while Person B sits around **`+202,000`**! A naive model sees zero similarity between them.

---

## Step 1: Linear Detrending (Removes Static DC Offset + Capacitive Ramp)

### Formula
For each channel $x_c(t)$ independently, fit a least-squares straight line $\hat{a}_c + \hat{b}_c t$ over the window and subtract it:
$$x_c^{(1)}(t) = x_c(t) - (\hat{a}_c + \hat{b}_c t)$$

### Worked Calculation on Person B (`ch1`)
* Fitted trend line: $\hat{a}_1 + \hat{b}_1 t = 200,160 + 1,000\,t \;\rightarrow\; [200160, 201160, 202160, 203160, 204160]$ *(note: subtracting this line also forces $\text{mean} = 0$!)*
* Subtracting the line:
  $$x_1^{(1)} = [200600 - 200160,\; 200300 - 201160,\; 202800 - 202160,\; 202400 - 203160,\; 204700 - 204160]$$
  $$x_1^{(1)} \approx [+600, -700, +800, -600, +700] \quad (\text{10x muscle} + \text{500 room hum})$$
* Similarly for `ch4`:
  $$x_4^{(1)} \approx [+700, -900, +1100, -700, +900] \quad (\text{10x muscle} + \text{500 room hum})$$

> [!tip] What Step 1 Achieved
> The `+200,000` DC offset and `+4,000` diagonal ramp (`99.2%` of raw variance in `fig01` Panel A1) are **100% gone**.

---

## Step 2: 20 Hz High-Pass Butterworth Filter (Removes Curved `0–20 Hz` Drift)

### Formula
Apply a zero-phase 4th-order Butterworth high-pass filter ($f_s = 228\text{ Hz}$, cutoff $f_c = 20\text{ Hz}$) forward and backward (`sosfiltfilt`):
$$x_c^{(2)}(t) = \mathcal{H}_{\text{HP}, 20\text{ Hz}}\!\left(x_c^{(1)}(t)\right)$$

* **Why zero-phase (`sosfiltfilt`)?** Filtering forward and backward cancels phase delay, so muscle burst peaks stay aligned at the exact same millisecond $t$ as IMU motion.
* **Effect (`fig01` Panel C1):** Drops `0–20 Hz` low-frequency wobble to $10^{-3}$, leaving `20–114 Hz` oscillations including the strong periodic component near `45.6 Hz` (working hypothesis: `50 Hz` mains interference scaled by `228/250`).

---

## Step 3: 43–57 Hz Bandstop / Notch Filter (Removes the Narrowband Periodic Peak)

### Formula
Apply a zero-phase 4th-order Butterworth bandstop filter across $[43\text{ Hz}, 57\text{ Hz}]$:
$$x_c^{(3)}(t) = \mathcal{H}_{\text{Notch}, 43\text{–}57\text{ Hz}}\!\left(x_c^{(2)}(t)\right)$$

* **Effect (`fig01_c1_area_comparison.png`):** In the illustrated `train_1, ch4, FIST` window, the `42–57 Hz` band holds **`86.8%` of integrated `>20 Hz` PSD power** (and the 4th-order notch removes **`90.1%`** of `RMS²` including filter skirts: `RMS: 90.1` $\rightarrow$ `28.4`), while keeping the `20–42 Hz` and `57–114 Hz` bands intact.

---

## Step 4: Spatial Common Average Reference — CAR (Removes Uniform Common-Mode Signals)

### Formula
At every single millisecond $t$, compute the average across all 8 channels and subtract it:
$$x_c^{(4)}(t) = x_c^{(3)}(t) - \frac{1}{8} \sum_{k=1}^{8} x_k^{(3)}(t)$$

### Worked Calculation (At $t = 0$)
Suppose a residual `+50` uniform common-mode offset slipped past the notch on all 8 channels:
* `ch1` = `+100 + 50 = +150`, `ch4` = `+200 + 50 = +250`, average across all 8 channels = `mean_signal + 50`
* Subtracting the 8-channel mean cancels `+50 - 50 = 0`, leaving the channel-relative waveform (assuming the synthetic signal's 8-channel mean is zero):
  * **Person A:** `ch1` = $[+10, -20, +30, -10, +20]$, `ch4` = $[+20, -40, +60, -20, +40]$
  * **Person B:** `ch1` = $[+100, -200, +300, -100, +200]$, `ch4` = $[+200, -400, +600, -200, +400]$

> [!note] Notice What Still Differs After Steps 1–4
> All additive uniform terms (offset, ramp, drift, uniform common mode) are gone, **but Person B is still `10x` larger than Person A**!

---

## Step 5: Per-Channel Window Summaries ($\mathbb{R}^{N \times 8} \rightarrow \mathbb{R}^{8}$)

### Formulas
1. **Root Mean Square (RMS — Amplitude Scale):**
   $$\text{RMS}_c = \sqrt{\frac{1}{N}\sum_{t=1}^{N} \left(x_c^{(4)}(t)\right)^2}$$
2. **Waveform Length (WL — Step-to-Step Wiggliness):**
   $$\text{WL}_c = \frac{1}{N-1}\sum_{t=1}^{N-1} \left|x_c^{(4)}(t+1) - x_c^{(4)}(t)\right|$$

### Worked Calculation (`ch1` & `ch4`)
* **Person A (`1x`):**
  * $\text{RMS}_1 = \sqrt{\frac{10^2 + (-20)^2 + 30^2 + (-10)^2 + 20^2}{5}} = \sqrt{\frac{1900}{5}} = \sqrt{380} = \mathbf{19.49}$
  * $\text{RMS}_4 = 2 \times \text{RMS}_1 = \mathbf{38.99}$
  * $\text{WL}_1 = \frac{|-20-10| + |30-(-20)| + |-10-30| + |20-(-10)|}{4} = \frac{30 + 50 + 40 + 30}{4} = \mathbf{37.50}$
* **Person B (`10x`):**
  * $\text{RMS}_1 = \mathbf{194.94}$ *(10x larger!)*
  * $\text{RMS}_4 = \mathbf{389.87}$ *(10x larger!)*
  * $\text{WL}_1 = \frac{300 + 500 + 400 + 300}{4} = \mathbf{375.00}$ *(10x larger!)*

---

## Step 6: Scale-Invariant Ratio Normalization (Cancels Uniform $\alpha_{\text{user}} > 0$!)

Suppose the sum across all 8 channels is $S = \sum_{k=1}^8 \text{RMS}_k = \mathbf{194.9}$ for Person A, and $\mathbf{1,949.0}$ for Person B (for $S > 0$; in Python code we guard against silent $S = 0$ windows with $S + 10^{-9}$).

### 1. Channel L1 Amplitude Share (`norm_ch_c` — Fig 02 Panels A, C, D)
$$\text{norm\_ch}_c^{(L_1)} = \frac{\text{RMS}_c}{\sum_{k=1}^{8}\text{RMS}_k}$$
*(Note: this is an **amplitude share**; a **power share** uses squared RMS, $\text{RMS}_c^2 / \sum_k \text{RMS}_k^2$.)*
* **Person A:** $\text{norm\_ch}_1 = \frac{19.49}{194.9} = \mathbf{0.100}$, $\quad \text{norm\_ch}_4 = \frac{38.99}{194.9} = \mathbf{0.200}$
* **Person B:** $\text{norm\_ch}_1 = \frac{194.94}{1949.0} = \mathbf{0.100}$, $\quad \text{norm\_ch}_4 = \frac{389.87}{1949.0} = \mathbf{0.200}$

### 2. Waveform Wiggliness Ratio (`ch_c_wl_over_rms` — Fig 02 Panel B)
$$\text{WL\_over\_RMS}_c = \frac{\text{WL}_c}{\text{RMS}_c}$$
* **Person A:** $\frac{37.50}{19.49} = \mathbf{1.924}$
* **Person B:** $\frac{375.00}{194.94} = \mathbf{1.924}$

### 3. Symmetric Pairwise Log-Ratio (`ratio_ch_i_ch_j` — Fig 05)
$$\text{ratio}_{1,4} = \log\left(\frac{\text{RMS}_1}{\text{RMS}_4}\right)$$
* **Person A:** $\log\left(\frac{19.49}{38.99}\right) = \log(0.5) = \mathbf{-0.693}$
* **Person B:** $\log\left(\frac{194.94}{389.87}\right) = \log(0.5) = \mathbf{-0.693}$

---

> [!success] Final Result: Exact Cancellation of Additive Offset & Uniform Gain ($\alpha_{\text{user}}$)
> | Feature | Raw Input (Person A vs. B) | Final Output (Person A vs. B) |
> | :--- | :--- | :--- |
> | `norm_ch1_rms` | `±30` vs. `+202,000` | **`0.100`** vs. **`0.100`** (Identical!) |
> | `norm_ch4_rms` | `±60` vs. `+202,000` | **`0.200`** vs. **`0.200`** (Identical!) |
> | `ch1_wl_over_rms` | `37.5` vs. `375.0` | **`1.924`** vs. **`1.924`** (Identical!) |
> | `ratio_ch1_ch4` | `10x` apart | **`-0.693`** vs. **`-0.693`** (Identical!) |
>
> *(Real-world scope note: this toy example proves exact cancellation when two users differ only by additive offset/drift/uniform common mode and a uniform positive scalar $\alpha_{\text{user}}$. Real unseen subjects can still differ in channel-specific impedance, armband placement/rotation, and anatomy—which is why Exp 2 also adds channel-relabeling-invariant sorted shares `srt_0..7` and validates everything empirically via 7-fold session `GroupKFold`!)*
