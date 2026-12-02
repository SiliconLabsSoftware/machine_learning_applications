# Evaluation Sheet - Ferencz Zoltán Székely

## Application Information

- **Application Name:** Sensory Wake Word Detection
- **SDK Version Used:** Simplicity SDK 2026.6.2 (all four Series 2 targets regenerated and built locally; BRD2601B clean-input build and hardware test on 2026-11-26); Gecko SDK 4.5.0 (previous Thunderboard Sense 2 build). Gecko SDK 4.5.1 is the configured target but is unavailable locally and remains unverified.
- **Board Used:** BRD2601B (xG24) for the 2026-11-26 clean-input build, UART, phrase, and LED checks; BRD4166A (Thunderboard Sense 2) for previous firmware flash and runtime model/phrase/LED checks on Gecko SDK 4.5.0. BRD2608A/B were generated and compiled but not tested on hardware.
- **Was dataset/model rebuilt? (Yes / No):** No. The existing `hello_gecko` Sensory VoiceHub 1.23.0 model was retained and initialized under THF Micro 8.5.4. No conversion or retraining was required.
- **Date:** 2026-11-26

## Phase 4 - Design and Develop

Capture developer experience during actual ML application development, including:

- Dataset work (if any)
- Model training (if any)
- Model preparation (if any)
- Embedded deployment

This sheet is intended to be lightweight and flexible.
Please document the steps you took, approximate time spent, and any friction encountered.
Please fill in the sections relevant to your application.
If a stage does not apply, mark N/A.

### 1. Data Collection (If Applicable)

**Optional Notes:** N/A. The existing dataset/model were retained; no new data was collected.

### 2. Model Training

**Optional Notes:** N/A. No model training or retraining was performed. Existing model provenance is Sensory VoiceHub 1.23.0, as identified in the model headers.

### 3. Model Preparation (Quantization / Conversion / Packaging)

**Optional Notes:** N/A. The existing Sensory model headers were used without conversion. No `.tflite` generation or MLTK dependency is used. The THF Micro SDK 8.5.4 package supplies the API headers and architecture-specific libraries; it contains no model conversion tool or conversion instructions. Its supplied development package imposes a limit of 107 recognitions and 11.43 hours. The two prebuilt architecture-specific `.a` runtime libraries are included in `app/lib/`. Sensory confirmed in writing on 2026-11-09 that `sensorylib.h` and `sensorytypes.h` may be distributed as-is in the public repository; the full SDK package remains excluded. The prebuilt keyword model assets are unchanged. **Approximate time:** N/A.

### 4. Model Deployment (Embedded Integration)

**Steps and evidence:** Ported the application to THF Micro 8.5.4 (`SensoryAlloc`, `SensoryProcessInit`, `SensoryProcessData`). The project links the public CM33 library for Series 2 and CM4 library for Series 1 from `app/lib/`, while retaining the older libraries for rollback. On 2026-11-06, BRD2601A, BRD2601B, BRD2608A, and BRD2608B were generated and built with Simplicity SDK 2026.6.2 and GCC 14.2.1. On 2026-11-09, after making the Sensory-approved headers part of `app/include/` and removing the local SDK header path from both projects, all four Series 2 targets were regenerated and rebuilt; each produced `.out` and `.s37` outputs, and the four checked-in `.s37` files were refreshed. On 2026-11-26, an isolated copy containing the project inputs, approved headers, libraries, and model—but not the ignored Sensory SDK/header staging folder—was generated and built for BRD2601B with Simplicity SDK 2026.6.2. Its `.out` and `.s37` were produced, and the `.s37` was flashed. UART captured “Hello Gecko” ID 1, “Bye Bye Gecko” ID 2, “Gecko Red” ID 3, and “Gecko Green” ID 4, each at 100% confidence; the user confirmed all expected LED states. Builds used the short output root because CMake failed its compiler check under the long Windows workspace path. The CM4/Thunderboard Sense 2 build was not run against Gecko SDK 4.5.1 because that version is not locally available. An earlier Gecko SDK 4.5.0 build and hardware check are retained as historical evidence only. BRD4166A firmware built with the new runtime was flashed and its model initialization succeeded; all four phrase/LED mappings were confirmed on the Sense 2 after repeats for initial misclassifications. BRD2608A/B were compiled but not tested on hardware. On 2026-11-09, Sensory confirmed in writing that `sensorylib.h` and `sensorytypes.h` may be included as-is in the public GitHub repository. The full SDK package remains ignored. Dedicated Series 2 and Series 1 CI jobs no longer have a repository-variable gate. The first CI run and the Gecko SDK 4.5.1 build remain pending.

**Approximate time:** Work spanned multiple sessions; hands-on time was not tracked. No precise total is available. Build and flash outputs and debugger observations provide the evidence above.

**Optional Notes:** No `.tflite` model is generated and no MLTK dependency remains in the application. The current model does not require retraining. The THF Micro libraries are in `app/lib/`, and the two approved API headers are included under `app/include/`; the full vendor package remains Git-ignored. Four Series 2 firmware images are available under `bin/<board>/`. Dedicated CI jobs are enabled but have not run yet; the Gecko SDK 4.5.1 build remains unverified.

### 5. Overall Development Reflection

- **Total Approximate Time to First Working Demo:** Not separately tracked. A working demo was confirmed on BRD2601B after the THF Micro 8.5.4 port.
- **Most Time-Consuming Stage:** Runtime/API compatibility work and local toolchain/SDK setup across Series 1 and Series 2.
- **Biggest Technical Friction:** The Windows workspace path exceeded CMake's object-path limit, requiring a short temporary build path. Gecko SDK 4.5.1 is unavailable locally, and the updated CI jobs have not yet run.
- **What Would Have Reduced Effort the Most?** Locally available Gecko SDK 4.5.1 for the Series 1 build and hardware verification.
- **Ease of Use Rating (Overall Phase 4 Experience):** 2 – Difficult. Assessment: the API port and local hardware demo succeeded, but separate SDK setup, workspace path limits, and the remaining unverified Series 1 SDK build caused substantial friction.
