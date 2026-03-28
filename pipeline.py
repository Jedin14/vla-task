from __future__ import annotations
import argparse
import logging
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)-7s  %(name)s — %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger('pipeline')
from starter_code.sim_env import SimEnv
from perception import Perceiver, canonical_scene_label
from projection import project_detections, projection_error
from robot_control import PickPlaceController
DEMO_PROMPTS = ['Pick up the red cube and place it in the blue bowl', 'Grab the yellow block and put it in the green container']

def run_pipeline(env: SimEnv, perceiver: Perceiver, controller: PickPlaceController, prompt: str, save_dir: Path | None=None, step_idx: int=0) -> bool:
    sep = '═' * 64
    log.info(sep)
    log.info('PROMPT  : %s', prompt)
    log.info(sep)
    log.info('[1/4] Capturing camera frame …')
    (rgb, depth, K, view_matrix) = env.get_camera_data()
    log.info('      rgb=%s  depth min/max=%.3f/%.3f m  K=\n%s', rgb.shape, depth.min(), depth.max(), np.round(K, 2))
    log.info('[2/4] Parsing prompt …')
    try:
        (pick_desc, place_desc) = perceiver.parse_prompt(prompt)
    except ValueError as exc:
        log.error('Prompt parsing failed: %s', exc)
        return False
    log.info("      PICK  : '%s'", pick_desc)
    if place_desc is not None:
        log.info("      PLACE : '%s'", place_desc)
    else:
        log.info('      PLACE : <none>')
    log.info('[2/4] Detecting objects in scene …')
    descriptions = [pick_desc] if place_desc is None else [pick_desc, place_desc]
    detections = perceiver.detect_objects(rgb, descriptions)
    if len(detections) < len(descriptions):
        log.error('Only %d/%d objects detected — aborting.', len(detections), len(descriptions))
        _save_annotated(rgb, detections, save_dir, step_idx, 'FAILED')
        return False
    for det in detections:
        log.info('      %-30s  centroid=%s  bbox=%s', det.label, det.centroid, det.bbox)
    _save_annotated(rgb, detections, save_dir, step_idx, 'detect')
    log.info('[3/4] Projecting detections to 3-D world coords …')
    world_coords = project_detections(detections, depth, K, view_matrix)
    if pick_desc not in world_coords or (place_desc is not None and place_desc not in world_coords):
        log.error('Projection failed for one or more objects.  Have: %s', list(world_coords.keys()))
        return False
    target_xyz = world_coords[pick_desc]
    log.info('      Pick  world XYZ: %s', np.round(target_xyz, 4))
    if place_desc is not None:
        dest_xyz = world_coords[place_desc]
        log.info('      Place world XYZ: %s', np.round(dest_xyz, 4))
    gt = env.get_object_ground_truth()
    _log_projection_errors(pick_desc, place_desc, target_xyz, world_coords.get(place_desc) if place_desc is not None else None, gt)
    log.info('[4/4] Executing pick-and-place sequence …')
    if place_desc is None:
        result = controller.execute_pick(target_xyz, target_label=canonical_scene_label(pick_desc))
    else:
        result = controller.execute(target_xyz, dest_xyz, target_label=canonical_scene_label(pick_desc))
    if result.success:
        log.info("✓  Pipeline completed successfully for prompt: '%s'", prompt)
    else:
        log.error('✗  Pipeline failed at step %d/%d: %s', result.steps_completed, result.total_steps, result.error)
    return result.success

def _save_annotated(rgb, detections, save_dir, step_idx: int, tag: str):
    if save_dir is None:
        return
    from perception import Perceiver
    annotated = _annotate(rgb, detections)
    bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    path = save_dir / f'step{step_idx:02d}_{tag}.jpg'
    cv2.imwrite(str(path), bgr)
    log.info('      Saved annotated frame → %s', path)

def _annotate(rgb: np.ndarray, detections) -> np.ndarray:
    out = rgb.copy()
    for det in detections:
        (x1, y1, x2, y2) = det.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(out, det.centroid, 6, (255, 80, 0), -1)
        cv2.putText(out, det.label[:28], (x1, max(0, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return out

def _log_projection_errors(pick_desc, place_desc, target_xyz, dest_xyz, gt: dict):

    def _find_gt(desc: str):
        canonical = canonical_scene_label(desc)
        if canonical in gt:
            return (np.array(gt[canonical]), canonical)
        desc_lower = desc.lower()
        for (label, xyz) in gt.items():
            parts = label.replace('_', ' ').split()
            if all((p in desc_lower for p in parts)):
                return (np.array(xyz), label)
        return (None, None)
    pairs = [(pick_desc, target_xyz)]
    if place_desc is not None and dest_xyz is not None:
        pairs.append((place_desc, dest_xyz))
    for (name, xyz) in pairs:
        (gt_xyz, gt_label) = _find_gt(name)
        if gt_xyz is not None:
            err = projection_error(xyz, gt_xyz)
            log.info("      Projection error vs ground truth ('%s'): %.4f m", gt_label, err)

def main():
    parser = argparse.ArgumentParser(description='VLA Pick & Place Pipeline', formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--prompt', '-p', type=str, default=None, help='Natural language command, e.g.\n"Pick up the red cube and place it in the blue bowl"\nor\n"pick the red cube"')
    parser.add_argument('--demo', action='store_true', help='Run both built-in demo prompts back-to-back.')
    parser.add_argument('--interactive', action='store_true', help='Start an interactive prompt loop.')
    parser.add_argument('--no-gui', action='store_true', help='Run PyBullet in headless (DIRECT) mode — no OpenGL window.')
    parser.add_argument('--hover-offset', type=float, default=0.18, help='Metres to hover above objects during pick/place (default: 0.18).')
    parser.add_argument('--save-frames', type=str, default=None, metavar='DIR', help='Directory to save annotated debug frames.')
    args = parser.parse_args()
    interactive = args.interactive or (args.prompt is None and not args.demo)
    prompts = DEMO_PROMPTS if args.demo else ([args.prompt] if args.prompt else [])
    gui = not args.no_gui
    save_dir = Path(args.save_frames) if args.save_frames else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    log.info('Initialising simulation environment …')
    env = SimEnv(gui=gui)
    log.info('Initialising perception module …')
    perceiver = Perceiver()
    log.info('Using perception backend: %s', perceiver.backend)
    controller = PickPlaceController(env, hover_offset=args.hover_offset, gui=gui)
    results = []
    if interactive:
        print('Type a prompt and press Enter. Examples: "pick the red cube" or "pick up the red cube and place it in the blue bowl". Submit an empty line to exit.')
        step_idx = 0
        while True:
            try:
                prompt = input('prompt> ').strip()
            except EOFError:
                prompt = ''
            if not prompt:
                break
            if step_idx > 0:
                log.info('Resetting scene for next prompt …')
                env.reset()
                time.sleep(1.0 if gui else 0.0)
            success = run_pipeline(env, perceiver, controller, prompt, save_dir=save_dir, step_idx=step_idx)
            results.append((prompt, success))
            step_idx += 1
    for (i, prompt) in enumerate(prompts):
        if i > 0:
            log.info('Resetting scene for next prompt …')
            env.reset()
            time.sleep(1.0 if gui else 0.0)
        success = run_pipeline(env, perceiver, controller, prompt, save_dir=save_dir, step_idx=i)
        results.append((prompt, success))
    log.info('')
    log.info('══ RESULTS ══════════════════════════════════════════════════════')
    for (prompt, ok) in results:
        status = '✓ SUCCESS' if ok else '✗ FAILED '
        log.info('  %s  |  %s', status, prompt)
    log.info('═' * 64)
    env.close()
    sys.exit(0 if all((ok for (_, ok) in results)) else 1)
if __name__ == '__main__':
    main()
