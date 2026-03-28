# SOLUTION

## Models

The main VLM in this project is `OpenAI GPT-4o` when `OPENAI_API_KEY` is available.

I chose `GPT-4o` because it can handle both language understanding and image understanding in one model. In simple terms, that gives two practical benefits for this task:

- it understands flexible prompt wording such as `yellow block` vs `yellow cube`
- it can ground the requested object directly from the camera image without training a custom detector

In this pipeline, `GPT-4o` is used for:

- prompt parsing: extract the pick object and destination object from free-form language
- vision grounding: return one bounding box per requested description

The local fallback is OpenCV HSV grounding:

- It maps prompt text to a color and a canonical shape (`cube` or `bowl`).
- It segments the color in HSV space.
- It rejects border-connected junk contours and picks the contour that best matches the expected shape.

I kept the perception module separate from the robot controller so the action stack does not depend on how detections are produced.

I also considered end-to-end VLAs such as `SmolVLA` and `NVIDIA Isaac GR00T N1.6`, but I did not use them as the main solution because they are better suited to robot-specific policy learning and usually need fine-tuning or adaptation for a new simulator, camera setup, and action space. For this assignment, a modular pipeline was a better fit and also matches the grading criteria more directly.

## 2D To 3D

For each detection I use the centroid pixel `(u, v)` and the simulator depth map:

```text
Z = depth[v, u]
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
```

where `fx`, `fy`, `cx`, and `cy` come from the camera intrinsic matrix `K`.

That gives a point in the pinhole camera frame. PyBullet's view matrix uses OpenGL camera coordinates, so I convert the pinhole point with:

```text
[X_gl, Y_gl, Z_gl] = [X, -Y, -Z]
```

Then I invert the view matrix to move from camera coordinates into the world frame.

## Control

The simulated robot arm is a `KUKA IIWA` arm loaded from PyBullet's `kuka_iiwa/model.urdf`.

The controller runs a simple top-down pick-and-place sequence:

1. Hover over the pick target
2. Descend to the grasp point
3. Close the gripper
4. Lift
5. Move above the destination
6. Open the gripper

I also fixed two simulator issues that were making the demo fail:

- The arm was using an IK setup that did not actually reach the requested pose reliably.
- The destination bowls were moving like loose objects, so the place target drifted during release.

## Perception Robustness

For this simulated setup, the perception stack is reasonably robust because:

- `GPT-4o` can understand natural prompt variations instead of relying on one exact phrase
- the fallback parser also supports multiple forms such as `pick the red cube`, `pick up the red cube`, and `grab the yellow block`
- the detector uses both color and shape cues, which helps separate cubes from bowls in the top-down scene

This is still strongest in a clean synthetic environment with known colors and simple geometry.

## Limitations

- The HSV fallback is tuned for this simulation and is not meant for cluttered or real-world scenes.
- The bowl is still a simple primitive stand-in, not a true hollow receptacle.
- Grasping is simulated with a constraint, not finger-joint contact.
- The pipeline assumes a fixed top-down grasp with `roll = pitch = yaw = 0`.
- The current grounding logic is robust for this tabletop task, but it is still color- and shape-dependent rather than fully open-world.

## Future Improvements

- Replace the current perception-plus-scripted-control stack with a learned VLA policy such as `SmolVLA` for end-to-end instruction-conditioned manipulation after adapting the simulator interface to the policy input/output format.
- Evaluate `NVIDIA Isaac GR00T N1.6` as a stronger future end-to-end robotics policy baseline for more robust language grounding, action generation, and recovery behavior.
- Fine-tune those VLA models on this simulator or a closely matched dataset, since they are not true plug-and-play replacements for this exact KUKA tabletop setup.
- Keep the current modular pipeline as a fallback and benchmarking path, since it is easier to debug and matches the assignment architecture requirements more directly.

## Run

```bash
pip install -r requirements.txt
python3 pipeline.py --demo --no-gui
python3 pipeline.py --prompt "Pick up the red cube and place it in the blue bowl"
```
