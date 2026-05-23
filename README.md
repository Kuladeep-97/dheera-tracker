# Isolator Glove Tracking & Analytics Pipeline V1.0

This repository contains the full ecosystem for autonomous isolator glove tracking, intervention logging, and custom AI model training. The system is designed to monitor isolator ports in real-time, accurately tracking when a glove enters a port, how long it is actively moving vs. idling, and logging these contiguous physical sessions for SOP compliance.

## 🚀 Features
* **High-Fidelity Tracking:** Uses a fine-tuned YOLOv11 model (`best.pt`) to detect black isolator gloves even in challenging lighting or when partially occluded.
* **Intelligent Port Assignment:** Dynamically assigns tracked gloves to specific spatial ROIs defined in `ports.json`.
* **Consistent Identification:** Glove IDs are strictly mapped to their corresponding ports (e.g., a glove in Port 6 is always logged as `Glove_ID: 6`), preventing ID swapping and ensuring clean logs.
* **Occlusion Resistance (Memory):** Features a 5-second grace period. If a glove is temporarily blocked from the camera's view (e.g., by a blue suit), the system retains its active state rather than erroneously ending the intervention.
* **Motion Thresholding:** Distinguishes between active mechanical work (moving) and passive holding/resting (idle).
* **Automated CSV Logging:** Outputs a precise timestamped log of all interventions.

---

## 📂 Repository Structure

### Inference Engine
* **`pipeline_v1.py`**: The core, standalone Python script that performs video reading, YOLO tracking, spatial math, motion detection, UI rendering, and CSV exporting.
* **`ports.json`**: Contains the polygon coordinate boundaries for each isolator port.
* **`best.pt`**: The trained YOLO weights.

### Cloud Training & Annotation Ecosystem
Because local CPU environments are not suitable for heavy AI training, the entire dataset generation and model training workflow has been migrated to Google Colab Jupyter Notebooks:
* **`colab_pipeline_v1.ipynb`**: For running the main inference engine (`pipeline_v1.py`) quickly on a cloud GPU.
* **`colab_auto_annotate.ipynb`**: Automates dataset generation using zero-shot YOLO-World and reference image filtering to extract training clips from raw videos.
* **`colab_train_yolo.ipynb`**: Takes the annotated dataset and fine-tunes the YOLOv11 model.
* **`colab_sam2_gloves.ipynb` / `colab_sam2_ports.ipynb`**: Tools for human-in-the-loop, point-prompted high-fidelity polygon generation using Meta's SAM 2.

---

## 🛠️ Guideline 1: Inference Execution (Local CPU)

Running the pipeline locally is recommended only for testing small video clips, as local CPU decoding and YOLO inference can be highly bottlenecked.

**Requirements:**
- Python 3.8+
- `pip install "ultralytics>=8.3.0" opencv-python-headless numpy`

**Execution:**
1. Ensure `input.mp4`, `ports.json`, `best.pt`, and `pipeline_v1.py` are all in the same folder.
2. Open your terminal in that folder.
3. Run `python3 pipeline_v1.py`
4. The output will be saved locally as `output_analytics_v1.mp4` and `analytics_v1.csv`.

*Note: For a full 7,500 frame video (~4 minutes), local CPU execution can take upwards of 40+ minutes.*

---

## ⚡ Guideline 2: Inference Execution (Colab GPU) - *Recommended*

Running the pipeline on Colab utilizes a free T4 GPU, which speeds up processing by up to 100x. The entire pipeline can run in just a few minutes.

**Execution:**
1. Go to [Google Colab](https://colab.research.google.com/) and upload `colab_pipeline_v1.ipynb`.
2. Once the notebook is open, go to **Runtime > Change runtime type** and select **T4 GPU**.
3. On the left-hand sidebar, click the **Folder icon** to open the Colab file explorer.
4. Upload the following 4 files directly into the root folder:
   - `input.mp4`
   - `ports.json`
   - `best.pt`
   - `pipeline_v1.py`
5. Click **Runtime > Run All** (or execute the cells sequentially).
6. The notebook will install dependencies, run the pipeline at high speed on the GPU, and automatically trigger a browser download for the finished `output_analytics_v1.mp4` and `analytics_v1.csv` files to your computer.

---

## 🧠 Guideline 3: Re-training the Model (The Colab Workflow)

If the environment changes or you need to track a different type of glove, you do not need to manually label thousands of images. Use the included cloud ecosystem:

1. **Auto-Annotation:** Open `colab_auto_annotate.ipynb` in Colab. Upload a raw video and a single reference image of the target glove (`reference_glove_0.jpg`). The script will use YOLO-World to find all objects, filter them based on the color profile of your reference image, ensure they fall inside the `ports.json` ROIs, and automatically generate a perfect YOLO-formatted dataset `.zip`.
2. **Model Training:** Open `colab_train_yolo.ipynb` in Colab. Upload your generated dataset `.zip` and run the notebook. It will fine-tune the YOLOv11 Nano model over 50 epochs and output a brand new `best.pt` weights file.
3. **Deploy:** Replace the old `best.pt` with your new one, and run `pipeline_v1.py`!

---

## 📊 Understanding the Analytics (CSV Log)

The output CSV (`analytics_v1.csv`) logs contiguous physical sessions. 

| Column | Description |
| :--- | :--- |
| **Action** | Always `COMPLETE` indicating a finished session. |
| **In_Time** | The exact timestamp (in seconds from the start of the video) the glove entered the port. |
| **Out_Time** | The exact timestamp the glove left the port (accounting for the 5s grace period). |
| **Active_Duration** | Total time (in seconds) the glove was actively moving during this intervention. |
| **Idle_Duration** | Total time (in seconds) the glove was static/resting during this intervention. |
| **Glove_ID** | The permanent ID tied to the port (e.g., `6` for Port 6). |
| **Active_Port** | The name of the port (e.g., `port_6`). |
| **Intervention_Num**| Sequential counter of how many distinct interventions have occurred in this specific port. |
| **Status** | `ACTIVE` if `Active_Duration` > `Idle_Duration`, else `IDLE`. |
