# Robotics AI Engineer — Take-Home Challenge: Language-Conditioned Pick & Place

**Deadline:** 48 hours from receipt
**Expected effort:** 6–8 hours

---

## Objective

Build a modular **Vision-Language-Action (VLA) pipeline** that accepts a natural language command and executes a pick-and-place task in a simulated robotic workcell.

**Example command:** `"Pick up the red cube and drop it into the blue bowl"`

---

## Provided Starter Code (`starter_code/`)

| File / API | Description |
|---|---|
| `sim_env.py` | PyBullet/MuJoCo environment — spawns robot, table, and randomized objects |
| Camera API | Returns `rgb (H×W×3)`, `depth (H×W)`, and intrinsic matrix `K` |
| Robot Control API | `move_to_pose(x, y, z, roll, pitch, yaw)` and `set_gripper(open: bool)` |

---

## What You Must Build

### 1. Perception & Grounding
- Parse the text prompt to identify the **target object** and **destination object**.
- Detect each object in the RGB image via **2D bounding boxes or segmentation masks**.
- Use a pre-trained VLM (e.g., Grounding DINO, OWL-ViT, GPT-4o vision, Claude Sonnet).

### 2. 2D → 3D Projection
- Extract the **centroid pixel** `(u, v)` from each detection.
- Back-project to 3D using the pinhole camera model:

```
Z = depth[v, u]
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
```

where `fx, fy, cx, cy` are read from the provided intrinsic matrix `K`.

### 3. Action Sequencing
Use the computed 3D coordinates to command the robot through a standard pick-and-place sequence:

```
1. move_to_pose(x, y, z + hover_offset, 0, 0, 0)   # hover above target
2. move_to_pose(x, y, z, 0, 0, 0)                  # descend to grasp height
3. set_gripper(open=False)                           # close gripper
4. move_to_pose(x, y, z + hover_offset, 0, 0, 0)   # lift object
5. move_to_pose(dx, dy, dz + hover_offset, 0, 0, 0) # move to destination
6. set_gripper(open=True)                            # release object
```

> **Assumption:** All objects can be grasped top-down — `roll=pitch=yaw=0` throughout.

---

## Rules

- **Do NOT train any model from scratch.**
- **Use off-the-shelf models or API calls** for vision-language reasoning.
- **Keep concerns separated:** the vision/grounding module must be decoupled from the robot control module.

---

## Evaluation Criteria

| Criterion | Weight | What We Look For |
|---|---|---|
| Architecture | 30% | Modular, clean separation of perception / projection / control |
| Perception Robustness | 30% | Handles prompt variations ("yellow block" vs "cube that is yellow") |
| Spatial Math | 20% | Correct pinhole camera back-projection |
| Documentation | 20% | Clear design rationale, trade-offs, and run instructions |

---

## Deliverables

### 1. Code
- Completed Python scripts implementing the full pipeline.

### 2. `SOLUTION.md`
Address the following:
- Which VLM/AI models you chose and **why**.
- How you implemented the **2D-to-3D coordinate transformation**.
- Current **limitations** and what you would improve given more time.

### 3. `demo.mp4`
- 1–2 minute screen recording.
- Must show at least **two different natural language prompts** executing successfully.
- Ensures evaluators can verify results even if there are local dependency issues.

---

## Suggested Project Structure

```
vla_task/
├── starter_code/
│   └── sim_env.py
├── perception.py       # VLM grounding + object detection
├── projection.py       # 2D pixel → 3D world coordinate math
├── robot_control.py    # Action sequencing using the provided API
├── pipeline.py         # Entry point — wires all modules together
├── SOLUTION.md
├── demo.mp4
└── requirements.txt
```

---

## Quick-Start

```bash
pip install -r requirements.txt
python pipeline.py --prompt "Pick up the red cube and place it in the blue bowl"
```