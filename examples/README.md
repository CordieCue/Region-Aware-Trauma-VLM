# Examples

Frames from our own testing where both stages are correct: the Sapiens2 outlines sit on the right body parts, and every Qwen3.5 label matches what is visible. Faces are blurred.

The pipeline was re-run on 845 frames saved from rover runs and field tests. Of these, 199 frames had an injury finding and at least four body regions in view. Each of those 199 was checked by eye, and only a handful passed both stages without a single wrong outline, false alarm or missed injury. The frames have no ground-truth labels, so "correct" means a visual check of the injury makeup (moulage) in the raw frame. The injury examples are therefore the best case, not typical output: see [Known failure modes](../README.md#known-failure-modes) for the rest.

Each folder holds:

| File | Contents |
| --- | --- |
| `input.jpg` | The raw camera frame |
| `sapiens.jpg` | Sapiens2 region outlines, plus the torso direction (arrow) and facing |
| `qwen.jpg` | The same outlines with Qwen's label for each region; coloured outlines are injured regions |
| `overview.jpg` | The three images side by side |
| `prediction.json` | Per region: injury, visibility and normalised box, plus torso orientation |

| Folder | What the pipeline reports |
| --- | --- |
| [`02_three_open_wounds_sitting`](02_three_open_wounds_sitting/) | Actor sitting, at night. **Arm-Right, Arm-Left and Leg-Left: Open**; the head, torso and right leg are None |
| [`03_closed_shin_injury_sitting`](03_closed_shin_injury_sitting/) | **Leg-Right: Closed** for a bruise on the right shin; every other region is None |
| [`04_closed_shin_injury_arm_raised`](04_closed_shin_injury_arm_raised/) | The same casualty from the side with an arm raised: still **Leg-Right: Closed**, with arms and legs separated correctly |
| [`05_open_arm_wound_standing`](05_open_arm_wound_standing/) | **Arm-Right: Open** for a blood-soaked bandage; the red shirt is correctly left as None. The head is above the frame |

## Field-testing gallery (`testing/`)

Team members recorded by the rover's camera during our own tests. Same files as above in each folder.

| Folder | What the pipeline reports |
| --- | --- |
| [`01_tent_sitting_on_floor`](testing/01_tent_sitting_on_floor/) | Sitting on the floor of a tent, knees up. No injury: every visible region None |
| [`02_tent_side_view_on_chair`](testing/02_tent_side_view_on_chair/) | Side view on a chair at a laptop. No injury; the far arm and leg are marked not assessable |
| [`03_standing_outdoors_at_night`](testing/03_standing_outdoors_at_night/) | Standing in a garden at night, arms crossed. No injury; all seven regions found in low light |
| [`04_sitting_indoors_eyes_closed`](testing/04_sitting_indoors_eyes_closed/) | Sitting cross-legged indoors, eyes closed. No injury |
| [`05_lying_open_arm_wound`](testing/05_lying_open_arm_wound/) | Lying on grass. **Arm-Right: Open**; every other visible region None |
| [`06_lying_open_leg_wound`](testing/06_lying_open_leg_wound/) | Lying on grass, right knee raised. **Leg-Right: Open**; every other visible region None |

Left and right always mean the casualty's own left and right, not the viewer's.
