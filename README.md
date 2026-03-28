# VLA Pick-and-Place Task

This project implements a modular Vision-Language-Action pipeline for a simulated robotic workcell.

The system:

- parses a natural-language instruction
- grounds the requested objects in the camera image
- projects the 2D detections into 3D world coordinates
- executes a top-down pick or pick-and-place motion in PyBullet

The simulated arm is a `KUKA IIWA` robot from PyBullet.

## Architecture

![Architecture](images/Architecture.jpg)

Pipeline flow:

- `perception.py`: parse the prompt and ground the requested objects in RGB
- `projection.py`: convert 2D centroid pixels into 3D world coordinates using depth and camera intrinsics
- `robot_control.py`: execute hover, descend, grasp, lift, move, and release
- `starter_code/sim_env.py`: provide the KUKA IIWA simulation, camera stream, and motion API

## Visual Results

Initial simulated workcell:

![Initial Scene](images/idle.png)

Red cube pickup example:

![Red Cube Pick](images/red_cube.png)

Yellow cube placed in the green container:

![Yellow Cube In Green Container](images/yellow_cube_in_green_container.png)

## Files

- `starter_code/sim_env.py`: simulation environment, camera API, and robot motion API
- `perception.py`: prompt parsing and object grounding
- `projection.py`: 2D pixel to 3D world-coordinate projection
- `robot_control.py`: pick and pick-and-place action sequencing
- `pipeline.py`: main entry point that wires all modules together
- `SOLUTION.md`: design choices, math, limitations, and future improvements

## Perception

The perception module uses `OpenAI GPT-4o` as the primary vision-language backend when `OPENAI_API_KEY` is available.

This helps because one model can both understand the instruction wording and ground the requested object in the image.

Use:

```bash
export OPENAI_API_KEY="your_key_here"
```

If OpenAI is unavailable, the system falls back to a local OpenCV HSV-based detector that:

- extracts color and shape from the prompt
- finds object regions in the RGB image
- returns bounding boxes and centroids for cubes and bowls

End-to-end VLAs such as `SmolVLA` or `NVIDIA Isaac GR00T N1.6` are good future directions, but for this exact task they would usually need simulator-specific adaptation or fine-tuning rather than working off the shelf.

## How It Works

1. Read the prompt
2. Detect the pick object and destination object in the RGB image
3. Use the centroid pixel and depth map to back-project into 3D
4. Send the resulting coordinates to the robot controller
5. Execute the pick-and-place sequence

## Install

```bash
pip install -r requirements.txt
```

## Run One Prompt

```bash
python3 pipeline.py --prompt "Pick up the red cube and place it in the blue bowl"
```

## Run Interactive Prompt Mode

```bash
python3 pipeline.py --interactive
```

Example prompts:

```bash
pick the red cube
pick the yellow cube
Pick up the red cube and place it in the blue bowl
Grab the yellow block and put it in the green container
```

## Run Demo Prompts

```bash
python3 pipeline.py --demo
```

## Run Headless

```bash
python3 pipeline.py --demo --no-gui
```

## Notes

- The pipeline is intentionally modular to match the assignment requirements.
- The robot uses a fixed top-down grasp with `roll = pitch = yaw = 0`.
- The current scene is optimized for this simulated tabletop setup.
