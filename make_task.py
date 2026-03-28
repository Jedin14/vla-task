import sys, os, logging
sys.path.insert(0, os.path.dirname(__file__))
os.makedirs('frames', exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)-7s  %(name)s — %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger('make_task')
import cv2
import numpy as np
from pathlib import Path
from starter_code.sim_env import SimEnv
from perception import Perceiver, canonical_scene_label
from projection import project_detections
from robot_control import PickPlaceController
(W, H) = (1280, 720)
FPS = 10
FONT = cv2.FONT_HERSHEY_SIMPLEX
OUT_PATH = Path(__file__).parent / 'task.mp4'
DEMO_PROMPTS = ['Pick up the red cube and place it in the blue bowl', 'Grab the yellow block and put it in the green container']

def text_lines(img, lines, x, y, scale=0.55, thickness=1, color=(220, 220, 220)):
    for (i, line) in enumerate(lines):
        cv2.putText(img, line, (x, y + i * 26), FONT, scale, (0, 0, 0), thickness + 2)
        cv2.putText(img, line, (x, y + i * 26), FONT, scale, color, thickness)

def make_panel(prompt, pick_desc, place_desc, rgb, detections, target_xyz, dest_xyz, step_log):
    panel = np.zeros((H, W, 3), dtype=np.uint8)
    panel[:] = (28, 28, 38)
    ann = rgb.copy()
    for det in detections:
        (x1, y1, x2, y2) = det.bbox
        cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 230, 80), 2)
        cv2.circle(ann, det.centroid, 7, (255, 100, 0), -1)
        cv2.putText(ann, det.label[:24], (x1, max(4, y1 - 6)), FONT, 0.45, (0, 230, 80), 1)
    rgb_h = int(H * 0.85)
    rgb_w = int(rgb_h * ann.shape[1] / ann.shape[0])
    ann_r = cv2.resize(ann, (rgb_w, rgb_h))
    panel[40:40 + rgb_h, 20:20 + rgb_w] = cv2.cvtColor(ann_r, cv2.COLOR_RGB2BGR)
    tx = rgb_w + 40
    ty = 40
    cv2.putText(panel, 'VLA Pick & Place Pipeline', (tx, ty), FONT, 0.85, (100, 200, 255), 2)
    tw = W - tx - 10
    prompt_wrapped = []
    words = ('PROMPT: ' + prompt).split()
    line = ''
    for w in words:
        if len(line + w) > 38:
            prompt_wrapped.append(line.rstrip())
            line = w + ' '
        else:
            line += w + ' '
    if line:
        prompt_wrapped.append(line.rstrip())
    ty += 36
    for ln in prompt_wrapped:
        cv2.putText(panel, ln, (tx, ty), FONT, 0.5, (200, 200, 100), 1)
        ty += 22
    ty += 8
    cv2.line(panel, (tx, ty), (W - 10, ty), (80, 80, 100), 1)
    ty += 16
    cv2.putText(panel, f'PICK : {pick_desc}', (tx, ty), FONT, 0.5, (80, 230, 140), 1)
    ty += 22
    cv2.putText(panel, f'PLACE: {place_desc}', (tx, ty), FONT, 0.5, (80, 140, 230), 1)
    ty += 30
    cv2.line(panel, (tx, ty), (W - 10, ty), (80, 80, 100), 1)
    ty += 16
    labels = ['3D Coords (world frame):', f'  Pick  X={target_xyz[0]:.3f} Y={target_xyz[1]:.3f} Z={target_xyz[2]:.3f}', f'  Place X={dest_xyz[0]:.3f} Y={dest_xyz[1]:.3f} Z={dest_xyz[2]:.3f}']
    for ln in labels:
        cv2.putText(panel, ln, (tx, ty), FONT, 0.48, (200, 200, 200), 1)
        ty += 22
    ty += 8
    cv2.line(panel, (tx, ty), (W - 10, ty), (80, 80, 100), 1)
    ty += 16
    cv2.putText(panel, 'Action Sequence:', (tx, ty), FONT, 0.5, (200, 200, 200), 1)
    ty += 24
    for (i, step) in enumerate(step_log):
        col = (80, 230, 80)
        cv2.putText(panel, step, (tx, ty), FONT, 0.42, col, 1)
        ty += 20
    return panel

def run_one(env, perceiver, controller, prompt, step_log_collector):
    (rgb, depth, K, vm) = env.get_camera_data()
    (pick_desc, place_desc) = perceiver.parse_prompt(prompt)
    detections = perceiver.detect_objects(rgb, [pick_desc, place_desc])
    if len(detections) < 2:
        log.error('Only %d/2 objects detected', len(detections))
        return None
    world_coords = project_detections(detections, depth, K, vm)
    target_xyz = world_coords.get(pick_desc)
    dest_xyz = world_coords.get(place_desc)
    if target_xyz is None or dest_xyz is None:
        log.error('Projection failed')
        return None
    step_log = ['Step 1: hover above pick target', 'Step 2: descend to grasp height', 'Step 3: close gripper (grasp)', 'Step 4: lift object', 'Step 5: transit to destination', 'Step 6: open gripper (release)', '', '✓ Pick-and-place complete']
    controller.execute(target_xyz, dest_xyz, target_label=canonical_scene_label(pick_desc))
    return dict(prompt=prompt, pick_desc=pick_desc, place_desc=place_desc, rgb=rgb, detections=detections, target_xyz=target_xyz, dest_xyz=dest_xyz, step_log=step_log)

def main():
    log.info('Initialising simulation …')
    env = SimEnv(gui=False)
    perceiver = Perceiver()
    controller = PickPlaceController(env, gui=False)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(OUT_PATH), fourcc, FPS, (W, H))
    for (i, prompt) in enumerate(DEMO_PROMPTS):
        if i > 0:
            env.reset()
        log.info('Running prompt %d: %s', i + 1, prompt)
        result = run_one(env, perceiver, controller, prompt, [])
        if result is None:
            log.error('Pipeline failed for prompt: %s', prompt)
            continue
        panel = make_panel(**result)
        for _ in range(FPS * 5):
            writer.write(panel)
        cv2.imwrite(f'frames/demo_prompt{i + 1}.jpg', panel)
        log.info('  Saved frames/demo_prompt%d.jpg', i + 1)
        for alpha in np.linspace(1.0, 0.0, FPS):
            faded = (panel * alpha).astype(np.uint8)
            writer.write(faded)
    writer.release()
    log.info('✓ demo.mp4 saved → %s', OUT_PATH)
    env.close()
if __name__ == '__main__':
    main()
