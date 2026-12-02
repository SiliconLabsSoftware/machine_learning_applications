# Sensory Wake Word Detection

This application uses Sensory TrulyHandsFree Micro (THF Micro) to recognize spoken phrases and control two board LEDs. The firmware API has been ported to THF Micro SDK 8.5.4. As in the existing Sensory sample, the architecture-specific prebuilt THF Micro libraries are included under `app/lib/`. Sensory confirmed in writing on 2026-11-09 that `sensorylib.h` and `sensorytypes.h` may be included as-is in the public GitHub repository; both headers are under `app/include/`. The full vendor SDK package remains excluded. The prebuilt keyword models remain under `app/include/model/`.

## Supported boards and SDKs

The application is configured for:

| Board | Target | Build status |
|---|---|---|
| xG24 Dev Kit | BRD2601A, BRD2601B | Simplicity SDK 2026.6.2 — both builds passed; BRD2601B hardware-tested 2026-11-26 |
| xG26 Dev Kit | BRD2608A, BRD2608B | Simplicity SDK 2026.6.2 — both builds passed |
| Thunderboard Sense 2 | BRD4166A | Gecko SDK 4.5.1 target — not locally available; 4.5.1 build remains unverified |

Prebuilt THF Micro 8.5.4 firmware for the four verified Series 2 targets is available in `bin/<board>/sensory_wakeupword_series_2.s37`. The existing `bin/efr32xg24_dev_kit/` and `bin/thunderboard_sense_2/` images are from the older sample and are not the 8.5.4 migration builds.

The xG26 kit microphone and two LEDs are required. Other boards may work if they provide a microphone and two LEDs and the selected SDK has matching board components, but they are not covered by the targeted CI jobs.

The xG24/xG26 projects use the Simplicity SDK. Thunderboard Sense 2 is a Series 1 device and uses Gecko SDK. Dedicated Sensory CI jobs are enabled without a repository-variable gate: Series 2 targets use Simplicity SDK 2026.6.2 and Sense 2 uses Gecko SDK 4.5.1. The Series 2 targets remain excluded from the repo-wide matrix, which is pinned to an older SDK. The 4.5.0 Sense 2 build is recorded separately and does not verify the configured 4.5.1 target. This project does not use the AI/ML SDK extension.

## Build from the command line

Install the Silicon Labs Configurator (`slc`), a compatible GNU Arm Embedded toolchain, and the SDK for your board. From the repository root:

The build uses these files from Sensory THF Micro 8.5.4. Sensory has approved public distribution of both API headers:

```text
app/lib/libTHFMicro_arm_cm4_silabs_v8.5.4.a
app/lib/libTHFMicro_arm_cm33_silabs_v8.5.4.a
app/include/sensorylib.h
app/include/sensorytypes.h
```

The full vendor archive, including demo assets not used by this project, remains ignored by Git. A clean public checkout contains the approved headers, runtime libraries, and models required to build; the prebuilt `.s37` images can also be flashed directly.

To flash a Series 2 image, use Simplicity Commander with the matching board image, for example:

```sh
commander flash application/voice/sensory_wakeupword/bin/brd2601b/sensory_wakeupword_series_2.s37
```

### xG24 or xG26 with Simplicity SDK 2026.6.2

```sh
slc generate \
  application/voice/sensory_wakeupword/app/sensory_wakeupword_series_2.slcp \
  --with brd2601b \
  -d target/sensory_wakeupword/brd2601b \
  --sdk-package-path <path-to-simplicity-sdk-2026.6.2> \
  --sdk-package-path . \
  --output-type cmake --toolchain gcc
cd target/sensory_wakeupword/brd2601b/cmake_gcc
cmake --workflow --preset project
```

Replace `brd2601b` with `brd2601a`, `brd2608a`, or `brd2608b` as needed. Run the CMake workflow from the generated `cmake_gcc` directory. The dedicated Series 2 CI job checks the `.out` and `.s37` outputs for all four targets.

On Windows, generate into a short output path if the workspace path causes CMake object-path warnings or compiler failures. These local builds used `C:\sbuild\series2\<board>` because the full workspace path exceeded the supported object-path length.

### Thunderboard Sense 2 with Gecko SDK 4.5.1

```sh
slc signature trust --sdk-package-path <path-to-gecko-sdk-4.5.1>
slc generate \
  application/voice/sensory_wakeupword/app/sensory_wakeupword_series_1.slcp \
  --with brd4166a -d target/sensory_wakeupword/brd4166a \
  --sdk-package-path <path-to-gecko-sdk-4.5.1> \
  --output-type cmake --toolchain gcc
cd target/sensory_wakeupword/brd4166a/cmake_gcc
cmake --workflow --preset project
```

The previously tested Thunderboard Sense 2 build produced `build/base/sensory_wakeupword_series_1.out`, `.hex`, and `.s37`, and linked the Cortex-M4 Sensory library. The Series 2 project links the Cortex-M33 library. The Sense 2 hardware/build check used Gecko SDK 4.5.0; the configured 4.5.1 build remains unverified locally. Its dedicated CI job now checks out Gecko SDK 4.5.1, but that job has not yet run.

## Runtime behavior

The default `hello_gecko` model recognizes “Hello Gecko”, “Bye Bye Gecko”, “Gecko Red”, and “Gecko Green”. Every recognized phrase is printed to the board’s VCOM UART. Recognition order controls the two LEDs:

| Recognition | LED behavior |
|---|---|
| First phrase | Both LEDs on |
| Second phrase | Both LEDs off |
| Third phrase | Red on, green off |
| Fourth phrase | Green on, red off |

Other included models are `go_silabs`, `voice_genie`, and `voice_genie_small`. Select a model by changing the model include paths in `app/app.c`. On 2026-11-26, a clean-input BRD2601B build using Simplicity SDK 2026.6.2 was flashed and tested. UART output recorded “Hello Gecko” (ID 1), “Bye Bye Gecko” (ID 2), “Gecko Red” (ID 3), and “Gecko Green” (ID 4), each at 100% confidence; the user confirmed the expected LED behavior for all four. On Thunderboard Sense 2, “Hello Gecko” was recognized as ID 1 and the user confirmed both LEDs lit. “Bye Bye Gecko” was initially classified as ID 3; on repeat it was recognized as ID 2 and the user confirmed both LEDs turned off. “Gecko Red” was recognized as ID 3 and only the red LED lit. “Gecko Green” was initially classified as ID 1, then recognized as ID 4 on repeat with only the green LED on. All four phrase mappings were confirmed on the Sense 2. Successful CI compilation alone does not confirm microphone capture or recognition quality.

## Model provenance and dependencies

The bundled models were created with Sensory VoiceHub and are embedded as Sensory model data in `app/include/model/`. The default `hello_gecko` model headers identify VoiceHub 1.23.0 and a minimum library version of 6.5.0. With THF Micro 8.5.4, this existing model allocated and initialized successfully on BRD2601B and BRD4166A; all four phrases were recognized on BRD2601B. The current package provides no model conversion utility or instructions, and no model regeneration was needed for this port. This application does not generate a `.tflite` file and does not depend on MLTK. Dataset collection and training are outside the firmware build.

The bundled model and the supplied evaluation runtime enforce development limits: the model headers state 107 recognitions and 11.43 hours. Retraining is not required for this unchanged model. A different model must be generated with a VoiceHub workflow that Sensory confirms is compatible with THF Micro 8.5.4, then its generated headers must replace the corresponding files in `app/include/model/`.

## Sensory runtime status

The application now uses the THF Micro 8.5.4 API (`SensoryAlloc`, `SensoryProcessInit`, and `SensoryProcessData`) and selects the Cortex-M4 library for Series 1 or Cortex-M33 library for Series 2. All four Series 2 targets generated and linked successfully with Simplicity SDK 2026.6.2 and GCC 14.2.1. The existing model initialized on BRD2601B and BRD4166A with 19,952 bytes of recognizer memory. On 2026-11-26, the BRD2601B clean-input firmware built with Simplicity SDK 2026.6.2 was flashed and tested. UART output confirmed IDs 1–4 for all four phrases at 100% confidence, and the user confirmed the expected LED behavior. BRD4166A firmware built with Gecko SDK 4.5.0, flashed, and initialized the model; “Hello Gecko” was recognized as ID 1 and both LEDs lit as expected. “Bye Bye Gecko” was initially misclassified as ID 3, then recognized as ID 2 on repeat, with both LEDs off as expected. “Gecko Red” was recognized as ID 3, with only the red LED on. “Gecko Green” was initially recognized as ID 1, then recognized as ID 4 on repeat with only the green LED on. BRD4166A has not yet been built against Gecko SDK 4.5.1.

The package README labels the libraries as development-only and documents limits of 107 recognition events and 11.43 hours. The two prebuilt architecture-specific libraries are included under `app/lib/`, and Sensory has approved public distribution of the two API headers included under `app/include/`. The full vendor SDK package remains Git-ignored. Dedicated CI jobs are enabled for the four Series 2 targets and BRD4166A, using their configured SDK versions; the first CI run is still pending. The general matrix skips the Series 2 application so it is not built with the older SDK baseline. The four Series 2 `.s37` images were generated locally with Simplicity SDK 2026.6.2 and GCC 14.2.1. The older checked-in libraries and firmware are retained for rollback and are not selected as the 8.5.4 migration outputs.

## License

Silicon Labs source files are governed by the MSLA. Sensory model and runtime licensing is governed by the existing [LICENSE](LICENSE) and applicable Sensory EULA. Sensory confirmed in writing that the two THF Micro 8.5.4 API headers may be included as-is in this public GitHub repository. The two architecture-specific prebuilt libraries are distributed as permitted; the full vendor SDK package is not included. The runtime remains development-only and enforces the limits documented above.
